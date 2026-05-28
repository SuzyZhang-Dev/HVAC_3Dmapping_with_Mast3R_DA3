"""
FastAPI application for remote OAK-D camera capture control on Jetson.

Wraps capture_save2jetson.py with an HTTP API and mobile-friendly web UI.
Run with: uvicorn main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import psutil
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
API_USERNAME   = os.getenv("API_USERNAME", "admin")
API_PASSWORD   = os.getenv("API_PASSWORD", "changeme")
CAPTURE_SCRIPT = os.getenv(
    "CAPTURE_SCRIPT",
    str(Path(__file__).parent / "capture_save2jetson.py"),
)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/home/iml/oakd_capture")
DISK_PATH  = os.getenv("DISK_PATH", "/")
PYTHON     = sys.executable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("capture-api")

# ── Auth ──────────────────────────────────────────────────────────────────────
security = HTTPBasic()


def verify(creds: HTTPBasicCredentials = Depends(security)) -> str:
    if creds.username != API_USERNAME or creds.password != API_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return creds.username


# ── Capture state ─────────────────────────────────────────────────────────────
@dataclass
class CaptureState:
    process:              Optional[asyncio.subprocess.Process] = None
    is_running:           bool  = False
    is_paused:            bool  = False
    save_fps:             int   = 2
    max_frames:           int   = 500
    delay:                int   = 0
    fps:                  int   = 30
    gyro_threshold:       float = 5.0
    uturn_threshold:      float = 150.0
    start_time:           float = 0.0
    countdown_remaining:  int   = 0
    completed_frames:     int   = 0   # persists after stop
    exp_dir:              Optional[str] = None
    _monitor_task:        Optional[asyncio.Task] = None
    # Static-block motion state — driven by `[motion] state=...` lines emitted
    # by the capture subprocess. Surfaced via /capture/status so the UI can
    # show a stabilization progress bar and a "static blocks captured" count.
    motion_state:          str   = "MOVING"
    stabilize_progress:    float = 0.0     # 0..1, only meaningful when STABILIZING
    static_blocks_captured: int  = 0
    current_block_id:      Optional[int] = None


state = CaptureState()
app   = FastAPI(title="Jetson OAK-D Capture API")


# ── Helpers ───────────────────────────────────────────────────────────────────
def _count_saved_frames() -> int:
    if not state.exp_dir:
        return 0
    frames_dir = Path(state.exp_dir) / "frames"
    if not frames_dir.exists():
        return 0
    return sum(
        1 for d in frames_dir.iterdir()
        if d.is_dir() and d.name.startswith("frame_")
    )


def _find_latest_image() -> Optional[Path]:
    """Return the most recently saved rgb.jpg, scoped to the latest experiment.

    Previously this used rglob across ALL experiments, which was slow and
    occasionally returned a frame from a stale session. We now first find the
    most recent exp_* directory, then look only inside it.
    """
    output = Path(OUTPUT_DIR)
    if not output.exists():
        return None
    # Find the most recent exp_* directory by mtime
    exps = [d for d in output.iterdir()
            if d.is_dir() and d.name.startswith("exp_")]
    if not exps:
        return None
    latest_exp = max(exps, key=lambda d: d.stat().st_mtime)
    # Look only inside the latest experiment
    images = list(latest_exp.rglob("rgb.jpg"))
    if not images:
        return None
    return max(images, key=lambda p: p.stat().st_mtime)


def _disk_usage() -> dict:
    usage = psutil.disk_usage(DISK_PATH)
    return {
        "disk_total_gb": round(usage.total / (1024**3), 2),
        "disk_used_gb":  round(usage.used  / (1024**3), 2),
        "disk_free_gb":  round(usage.free  / (1024**3), 2),
    }


def _parse_motion_line(payload: str):
    """Update state.* fields from a `[motion] state=... k=v k=v` payload.

    Tolerates unknown keys and unparseable values; never raises.
    """
    fields = {}
    for tok in payload.split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        fields[k] = v

    new_state = fields.get("state")
    if new_state:
        state.motion_state = new_state
        if new_state == "MOVING":
            # Reset progress so the UI bar collapses immediately.
            state.stabilize_progress = 0.0
            state.current_block_id   = None
        elif new_state == "STABILIZING":
            # Initial entry has no progress field; subsequent ticks do.
            if "progress" not in fields:
                state.stabilize_progress = 0.0
        elif new_state in ("CAPTURING", "STATIC_OK"):
            state.stabilize_progress = 1.0

    if "progress" in fields:
        try:
            state.stabilize_progress = max(0.0, min(1.0, float(fields["progress"])))
        except ValueError:
            pass
    if "block_id" in fields:
        try:
            state.current_block_id = int(fields["block_id"])
        except ValueError:
            pass
    if "blocks_captured" in fields:
        try:
            state.static_blocks_captured = int(fields["blocks_captured"])
        except ValueError:
            pass


async def _monitor_process():
    """Watch subprocess stdout; update state.exp_dir, completed_frames, motion."""
    proc = state.process
    if proc is None or proc.stdout is None:
        return
    try:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            decoded = line.decode(errors="replace").strip()
            log.info(f"[script] {decoded}")

            if "Experiment directory" in decoded and ":" in decoded:
                state.exp_dir = decoded.split(":", 1)[1].strip()

            if "saved frame_" in decoded:
                state.completed_frames = _count_saved_frames()

            if decoded.startswith("[motion] "):
                _parse_motion_line(decoded[len("[motion] "):])

    except asyncio.CancelledError:
        pass
    finally:
        if proc.returncode is None:
            await proc.wait()
        state.is_running          = False
        state.is_paused           = False
        state.countdown_remaining = 0
        log.info(f"[monitor] Capture exited with code {proc.returncode}")


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/capture/start")
async def capture_start(
    save_fps:        int   = 2,
    max_frames:      int   = 500,
    delay:           int   = 0,
    fps:             int   = 30,
    gyro_threshold:  float = 5.0,
    uturn_threshold: float = 150.0,
    _user: str = Depends(verify),
):
    if state.is_running:
        raise HTTPException(status_code=409, detail="Capture already running")

    cmd = [
        PYTHON, "-u", CAPTURE_SCRIPT,
        "--output",          OUTPUT_DIR,
        "--fps",             str(fps),
        "--save_fps",        str(save_fps),
        "--max_frames",      str(max_frames),
        "--delay",           str(delay),
        "--gyro_threshold",  str(gyro_threshold),
        "--uturn_threshold", str(uturn_threshold),
    ]
    log.info(f"Starting capture: {' '.join(cmd)}")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    state.process              = proc
    state.is_running           = True
    state.is_paused            = False
    state.save_fps             = save_fps
    state.max_frames           = max_frames
    state.delay                = delay
    state.fps                  = fps
    state.gyro_threshold       = gyro_threshold
    state.uturn_threshold      = uturn_threshold
    state.start_time           = time.time()
    state.countdown_remaining  = delay
    state.completed_frames     = 0
    state.exp_dir              = None
    # Reset static-block tracking for the new session.
    state.motion_state          = "MOVING"
    state.stabilize_progress    = 0.0
    state.static_blocks_captured = 0
    state.current_block_id      = None
    state._monitor_task        = asyncio.create_task(_monitor_process())

    return {"status": "started", "pid": proc.pid}


@app.post("/capture/pause")
async def capture_pause(_user: str = Depends(verify)):
    if not state.is_running or state.process is None:
        raise HTTPException(status_code=400, detail="No capture running")
    if state.is_paused:
        raise HTTPException(status_code=400, detail="Already paused")
    try:
        os.kill(state.process.pid, signal.SIGSTOP)
        state.is_paused = True
        log.info("Capture paused")
        return {"status": "paused"}
    except ProcessLookupError:
        state.is_running = False
        raise HTTPException(status_code=400, detail="Process not found")


@app.post("/capture/resume")
async def capture_resume(_user: str = Depends(verify)):
    if not state.is_running or state.process is None:
        raise HTTPException(status_code=400, detail="No capture running")
    if not state.is_paused:
        raise HTTPException(status_code=400, detail="Not paused")
    try:
        os.kill(state.process.pid, signal.SIGCONT)
        state.is_paused = False
        log.info("Capture resumed")
        return {"status": "resumed"}
    except ProcessLookupError:
        state.is_running = False
        raise HTTPException(status_code=400, detail="Process not found")


@app.post("/capture/stop")
async def capture_stop(_user: str = Depends(verify)):
    if not state.is_running or state.process is None:
        raise HTTPException(status_code=400, detail="No capture running")

    pid = state.process.pid
    log.info(f"Stopping capture (pid={pid})")

    if state.is_paused:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass

    try:
        state.process.terminate()
        try:
            await asyncio.wait_for(state.process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            state.process.kill()
            await state.process.wait()
    except ProcessLookupError:
        pass

    state.is_running          = False
    state.is_paused           = False
    state.countdown_remaining = 0
    log.info("Capture stopped")
    return {"status": "stopped"}


@app.get("/capture/status")
async def capture_status(_user: str = Depends(verify)):
    if state.is_running:
        state.completed_frames = _count_saved_frames()

    countdown_remaining = 0
    if state.is_running and state.delay > 0:
        elapsed             = time.time() - state.start_time
        countdown_remaining = max(0, int(state.delay - elapsed))
        state.countdown_remaining = countdown_remaining

    if not state.is_running:
        status_label = "IDLE"
    elif countdown_remaining > 0:
        status_label = "COUNTDOWN"
    elif state.is_paused:
        status_label = "PAUSED"
    else:
        status_label = "RUNNING"

    return {
        "is_running":             state.is_running,
        "is_paused":              state.is_paused,
        "status":                 status_label,
        "completed_frames":       state.completed_frames,
        "total_frames":           state.max_frames,
        "countdown_remaining":    countdown_remaining,
        "motion_state":           state.motion_state,
        "stabilize_progress":     state.stabilize_progress,
        "static_blocks_captured": state.static_blocks_captured,
        "current_block_id":       state.current_block_id,
        **_disk_usage(),
    }


@app.get("/preview/latest")
async def preview_latest(_user: str = Depends(verify)):
    img = _find_latest_image()
    if img is None:
        raise HTTPException(status_code=404, detail="No frames available")
    return FileResponse(
        str(img),
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/experiments")
async def list_experiments(_user: str = Depends(verify)):
    output = Path(OUTPUT_DIR)
    if not output.exists():
        return []
    experiments = []
    for d in sorted(output.iterdir(), reverse=True):
        if not d.is_dir() or not d.name.startswith("exp_"):
            continue
        files      = list(d.rglob("*"))
        file_count = sum(1 for f in files if f.is_file())
        size_mb    = round(sum(f.stat().st_size for f in files if f.is_file()) / (1024**2), 2)
        created    = datetime.fromtimestamp(d.stat().st_ctime).isoformat()
        experiments.append({
            "name":       d.name,
            "created":    created,
            "file_count": file_count,
            "size_mb":    size_mb,
        })
    return experiments


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_path = Path(__file__).parent / "frontend.html"
    return HTMLResponse(html_path.read_text())


# ── Lifecycle ─────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def on_startup():
    if API_PASSWORD == "changeme":
        log.warning("DEFAULT CREDENTIALS IN USE — change API_PASSWORD in .env before deploying!")
    log.info(f"Capture script : {CAPTURE_SCRIPT}")
    log.info(f"Output dir     : {OUTPUT_DIR}")


@app.on_event("shutdown")
async def on_shutdown():
    if state.is_running and state.process:
        log.info("Server shutting down — stopping capture subprocess")
        try:
            state.process.terminate()
            await asyncio.wait_for(state.process.wait(), timeout=3.0)
        except Exception:
            state.process.kill()
