"""
FastAPI application for remote OAK-D camera capture control on Jetson.

Wraps capture_save2jetson.py with an HTTP API and mobile-friendly web UI.
Run with: uvicorn main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import logging
import os
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import psutil
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status

load_dotenv()  # reads .env file in current directory
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

# ── Configuration ─────────────────────────────────────────────────────────────
API_USERNAME = os.getenv("API_USERNAME", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "changeme")
CAPTURE_SCRIPT_FIXED = os.getenv(
    "CAPTURE_SCRIPT_FIXED",
    str(Path(__file__).parent / "capture_save2jetson.py"),
)
CAPTURE_SCRIPT_ADAPTIVE = os.getenv(
    "CAPTURE_SCRIPT_ADAPTIVE",
    str(Path(__file__).parent / "capture_adaptive.py"),
)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/home/iml/oakd_capture")
DISK_PATH = os.getenv("DISK_PATH", "/")  # path to check disk usage
# Use the same Python interpreter that's running this process (venv-aware)
PYTHON = sys.executable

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
    process: Optional[asyncio.subprocess.Process] = None
    is_running: bool = False
    is_paused: bool = False
    save_fps: int = 2
    max_frames: int = 50
    delay: int = 0
    fps: int = 30
    mode: str = "fixed"  # "fixed" or "adaptive"
    start_time: float = 0.0
    countdown_remaining: int = 0
    exp_dir: Optional[str] = None
    _monitor_task: Optional[asyncio.Task] = None


state = CaptureState()

app = FastAPI(title="Jetson OAK-D Capture API")


# ── Helpers ───────────────────────────────────────────────────────────────────
def _count_saved_frames() -> int:
    """Count frame_NNNNNN directories in the current experiment."""
    if not state.exp_dir:
        return 0
    frames_dir = Path(state.exp_dir) / "frames"
    if not frames_dir.exists():
        return 0
    return sum(1 for d in frames_dir.iterdir() if d.is_dir() and d.name.startswith("frame_"))


def _find_latest_image() -> Optional[Path]:
    """Find the most recently modified rgb.jpg across all experiments."""
    output = Path(OUTPUT_DIR)
    if not output.exists():
        return None
    # Search all rgb.jpg files, return newest
    images = list(output.rglob("rgb.jpg"))
    if not images:
        return None
    return max(images, key=lambda p: p.stat().st_mtime)


def _disk_usage() -> dict:
    usage = psutil.disk_usage(DISK_PATH)
    return {
        "disk_total_gb": round(usage.total / (1024**3), 2),
        "disk_used_gb": round(usage.used / (1024**3), 2),
        "disk_free_gb": round(usage.free / (1024**3), 2),
    }


async def _monitor_process():
    """Background task: watch subprocess stdout and update state."""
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

            # Detect experiment directory from script output
            if "Experiment directory" in decoded and ":" in decoded:
                state.exp_dir = decoded.split(":", 1)[1].strip()

            # Update countdown from output like "3... 2... 1..."
            if "Starting in" in decoded:
                state.countdown_remaining = state.delay

    except asyncio.CancelledError:
        pass
    finally:
        # Process ended
        if proc.returncode is None:
            await proc.wait()
        state.is_running = False
        state.is_paused = False
        state.countdown_remaining = 0
        log.info(f"[monitor] Capture process exited with code {proc.returncode}")


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/capture/start")
async def capture_start(
    save_fps: int = 2,
    max_frames: int = 50,
    delay: int = 0,
    fps: int = 30,
    mode: str = "fixed",
    motion_threshold: float = 10.0,
    min_save_fps: int = 1,
    max_save_fps: int = 8,
    segment_size: int = 45,
    overlap_frames: int = 5,
    _user: str = Depends(verify),
):
    if state.is_running:
        raise HTTPException(status_code=409, detail="Capture already running")

    if mode == "adaptive":
        cmd = [
            PYTHON, CAPTURE_SCRIPT_ADAPTIVE,
            "--output", OUTPUT_DIR,
            "--fps", str(fps),
            "--max_frames", str(max_frames),
            "--delay", str(delay),
            "--motion_threshold", str(motion_threshold),
            "--min_save_fps", str(min_save_fps),
            "--max_save_fps", str(max_save_fps),
            "--segment_size", str(segment_size),
            "--overlap_frames", str(overlap_frames),
        ]
    else:
        cmd = [
            PYTHON, CAPTURE_SCRIPT_FIXED,
            "--output", OUTPUT_DIR,
            "--fps", str(fps),
            "--save_fps", str(save_fps),
            "--max_frames", str(max_frames),
            "--delay", str(delay),
        ]
    log.info(f"Starting capture ({mode}): {' '.join(cmd)}")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    state.process = proc
    state.is_running = True
    state.is_paused = False
    state.save_fps = save_fps
    state.max_frames = max_frames
    state.delay = delay
    state.fps = fps
    state.mode = mode
    state.start_time = time.time()
    state.countdown_remaining = delay
    state.exp_dir = None

    # Launch background monitor
    state._monitor_task = asyncio.create_task(_monitor_process())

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

    # Resume first if paused, otherwise SIGTERM won't be delivered
    if state.is_paused:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass

    try:
        state.process.terminate()  # SIGTERM
        try:
            await asyncio.wait_for(state.process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            state.process.kill()  # SIGKILL fallback
            await state.process.wait()
    except ProcessLookupError:
        pass

    state.is_running = False
    state.is_paused = False
    state.countdown_remaining = 0
    log.info("Capture stopped")
    return {"status": "stopped"}


@app.get("/capture/status")
async def capture_status(_user: str = Depends(verify)):
    completed = _count_saved_frames() if state.is_running else 0

    # Update countdown estimate
    countdown_remaining = 0
    if state.is_running and state.delay > 0:
        elapsed = time.time() - state.start_time
        countdown_remaining = max(0, int(state.delay - elapsed))
        state.countdown_remaining = countdown_remaining

    # Determine status label
    if not state.is_running:
        status_label = "IDLE"
    elif countdown_remaining > 0:
        status_label = "COUNTDOWN"
    elif state.is_paused:
        status_label = "PAUSED"
    else:
        status_label = "RUNNING"

    return {
        "is_running": state.is_running,
        "is_paused": state.is_paused,
        "status": status_label,
        "completed_frames": completed,
        "total_frames": state.max_frames if state.is_running else 0,
        "countdown_remaining": countdown_remaining,
        **_disk_usage(),
    }


@app.get("/preview/latest")
async def preview_latest(_user: str = Depends(verify)):
    img = _find_latest_image()
    if img is None:
        raise HTTPException(status_code=404, detail="No frames available")
    return FileResponse(str(img), media_type="image/jpeg")


@app.get("/experiments")
async def list_experiments(_user: str = Depends(verify)):
    output = Path(OUTPUT_DIR)
    if not output.exists():
        return []

    experiments = []
    for d in sorted(output.iterdir(), reverse=True):
        if not d.is_dir() or not d.name.startswith("exp_"):
            continue
        files = list(d.rglob("*"))
        file_count = sum(1 for f in files if f.is_file())
        total_size_mb = round(sum(f.stat().st_size for f in files if f.is_file()) / (1024**2), 2)
        created = datetime.fromtimestamp(d.stat().st_ctime).isoformat()
        experiments.append({
            "name": d.name,
            "created": created,
            "file_count": file_count,
            "size_mb": total_size_mb,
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
        log.warning("⚠️  DEFAULT CREDENTIALS IN USE — change API_PASSWORD before exposing publicly!")
    log.info(f"Capture script (fixed): {CAPTURE_SCRIPT_FIXED}")
    log.info(f"Capture script (adaptive): {CAPTURE_SCRIPT_ADAPTIVE}")
    log.info(f"Output directory: {OUTPUT_DIR}")


@app.on_event("shutdown")
async def on_shutdown():
    if state.is_running and state.process:
        log.info("Server shutting down — stopping capture subprocess")
        try:
            state.process.terminate()
            await asyncio.wait_for(state.process.wait(), timeout=3.0)
        except Exception:
            state.process.kill()
