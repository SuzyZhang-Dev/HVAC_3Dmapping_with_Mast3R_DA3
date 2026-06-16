"""
exp_config.py
-------------
Shared utility: load, validate, and update an experiment's config.txt.

Usage in any pipeline script:
    from exp_config import load_config, get_paths, update_config

    cfg   = load_config(exp_dir)
    paths = get_paths(exp_dir)
    update_config(exp_dir, {"overall_verdict": "GOOD"})
"""

from pathlib import Path


# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULTS = {
    # Metadata
    "note"                    : "",
    "scene_type"              : "",
    "lighting"                : "",
    "video_source"            : "",
    "duct_diameter_mm"        : "",

    # Source strategy
    "input_source"            : "video",   # video / oakd
    # Default changed 2026-05-20: fused = per-frame affine-fit of DA3 to
    # stereo. Stereo alone is noisy and full of holes on metallic HVAC
    # surfaces; DA3 alone has good shape but per-segment scale drifts.
    # Fused gets DA3's smooth coverage + stereo's metric calibration.
    # Requires fuse_stereo_da3.py to have been run on the segment first
    # (creates depth_fused.npy per frame).
    "depth_source"            : "fused",      # da3 / stereo / fused

    # Frame extraction
    "extract_fps"             : "2",
    "extract_max_frames"      : "50",
    "blur_threshold"          : "1.0",
    "warmup_skip_frames"      : "4",   # drop first N frames (oakd stereo warmup); 0 to keep all

    # MASt3R
    "mast3r_image_size"       : "512",
    "mast3r_optim_level"      : "refine+depth",
    "mast3r_scenegraph"       : "swin-16", #swin-8 or swin-12
    "mast3r_lr1"              : "0.07",
    "mast3r_niter1"           : "300",
    "mast3r_lr2"              : "0.01",
    "mast3r_niter2"           : "300",
    "mast3r_min_conf_thr"     : "1.5",
    "mast3r_shared_intrinsics": "true",
    "mast3r_matching_conf_thr" : "0.0",

    # DA3
    "da3_model"               : "DA3-LARGE",

    # Back-Projection
    # backproj:
    # depth_range: [0.5, 4.0]
    # valid_filter:
    #     window: 5
    #     ratio_threshold: 0.8
    # outlier_filter:
    #     window: 7
    #     deviation: 0.3
    # post_processing:
    #     sor: {enabled: true, nb_neighbors: 20, std_ratio: 2.5}
    #     radius: {enabled: false, nb_points: 10, radius: 0.10}

    # Results (auto-written by scripts)
    "mast3r_pose_time_sec"    : "",   # running time
    "pose_check_result"       : "",
    "depth_scale_result"      : "",
    "overall_verdict"         : "",
}

REQUIRED_FOR = {
    "extract" : ["video_source"],
    "mast3r"  : [],
    "da3"     : [],
    "backproj": [],
    "eval"    : [],
}

# Image filename per input source
SOURCE_IMAGE = {
    "video" : "rgb.jpg",
    "oakd"  : "mono_left.jpg",
}

# Depth filename per depth source
SOURCE_DEPTH = {
    "da3"    : "depth_da3.npy",
    "stereo" : "depth_stereo.npy",
    "fused"  : "depth_fused.npy",
}


# ── Load ─────────────────────────────────────────────────────────────────────

def load_config(exp_dir):
    exp_dir     = Path(exp_dir)
    config_path = exp_dir / "config.txt"

    if not config_path.exists():
        raise FileNotFoundError(
            f"config.txt not found in {exp_dir}\n"
            f"Run:  python script/video_feed/new_experiment.py"
        )

    cfg = dict(DEFAULTS)

    with open(config_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key   = key.strip().lower().replace(" ", "_")
            value = value.split("#")[0].strip()   # strip inline comments
            if value:
                cfg[key] = value

    cfg["_exp_dir"] = str(exp_dir.resolve())
    return cfg


# ── Update (auto-write results back to config.txt) ───────────────────────────

def update_config(exp_dir, updates: dict):
    """
    Update specific fields in config.txt in-place.
    If a field exists, its value is replaced.
    If a field does not exist, it is appended at the end.
    """
    exp_dir     = Path(exp_dir)
    config_path = exp_dir / "config.txt"

    lines     = config_path.read_text().splitlines()
    remaining = dict(updates)

    new_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.partition(":")[0].strip().lower().replace(" ", "_")
        if key in remaining:
            new_lines.append(f"{key:<30} : {remaining.pop(key)}")
        else:
            new_lines.append(line)

    # Append fields not found in the file
    if remaining:
        new_lines.append("")
        new_lines.append("# Auto-written by pipeline scripts")
        for k, v in remaining.items():
            new_lines.append(f"{k:<30} : {v}")

    config_path.write_text("\n".join(new_lines) + "\n")


# ── Paths ────────────────────────────────────────────────────────────────────

def get_paths(exp_dir) -> dict:
    exp_dir = Path(exp_dir).resolve()
    return {
        "exp_dir"      : exp_dir,
        "frames_dir"   : exp_dir / "frames",
        "mast3r_dir"   : exp_dir / "mast3r_output",
        "final_dir"    : exp_dir / "final_output",
        "eval_dir"     : exp_dir / "eval",
        "config_file"  : exp_dir / "config.txt",
        "poses_npy"    : exp_dir / "mast3r_output" / "poses.npy",
        "focals_npy"   : exp_dir / "mast3r_output" / "focals.npy",
        "pp_npy"       : exp_dir / "mast3r_output" / "principal_points.npy",
        "sparse_ply"   : exp_dir / "mast3r_output" / "sparse_pointcloud.ply",
        "dense_ply"    : exp_dir / "final_output"  / "dense_pointcloud.ply",
        "measurements" : exp_dir / "final_output"  / "measurements.json",
    }


def get_frame_dir(exp_dir, frame_idx: int) -> Path:
    """FrameBundle directory for a given frame index."""
    return Path(exp_dir) / "frames" / f"frame_{frame_idx:06d}"


def get_frame_image(exp_dir, frame_idx: int, input_source: str) -> Path:
    filename = SOURCE_IMAGE.get(input_source, "rgb.jpg")
    return get_frame_dir(exp_dir, frame_idx) / filename


def get_frame_depth(exp_dir, frame_idx: int, depth_source: str) -> Path:
    filename = SOURCE_DEPTH.get(depth_source, "depth_da3.npy")
    return get_frame_dir(exp_dir, frame_idx) / filename


def list_frame_dirs(exp_dir, apply_warmup_skip: bool = True) -> list:
    """Sorted list of frame_NNNNNN directories.

    If config.txt sets warmup_skip_frames=N (>0), the first N entries are
    filtered out to drop oakd stereo warmup frames. Pass
    apply_warmup_skip=False to bypass (e.g. for preview sheets that should
    show every captured frame).
    """
    frames_dir = Path(exp_dir) / "frames"
    if not frames_dir.exists():
        return []
    dirs = sorted([
        d for d in frames_dir.iterdir()
        if d.is_dir() and d.name.startswith("frame_")
    ])
    if apply_warmup_skip and (Path(exp_dir) / "config.txt").exists():
        try:
            skip = int(load_config(exp_dir).get("warmup_skip_frames", "0") or "0")
        except Exception:
            skip = 0
        if skip > 0:
            dirs = dirs[skip:]
    return dirs


def list_frame_images(exp_dir, input_source: str) -> list:
    """Sorted list of image paths across all frame bundles."""
    return [
        get_frame_image(exp_dir, i, input_source)
        for i, d in enumerate(list_frame_dirs(exp_dir))
    ]


# ── Validate ─────────────────────────────────────────────────────────────────

def validate_config(cfg: dict, step: str):
    missing = [f for f in REQUIRED_FOR.get(step, [])
               if not cfg.get(f, "").strip()]
    if missing:
        raise ValueError(
            f"config.txt missing required fields for '{step}': "
            + ", ".join(missing)
        )
    for field in ["scene_type", "lighting", "note"]:
        if not cfg.get(field, "").strip():
            print(f"  [config] '{field}' is empty — consider filling it in")


# ── Typed accessors ───────────────────────────────────────────────────────────

def cfg_int(cfg, key):   return int(cfg[key])
def cfg_float(cfg, key): return float(cfg[key])
def cfg_bool(cfg, key):  return cfg[key].strip().lower() in ("true", "1", "yes")
def cfg_str(cfg, key):   return cfg[key].strip()


# ── Pretty-print ──────────────────────────────────────────────────────────────

def print_config(cfg: dict):
    print(f"\n── Experiment: {cfg['_exp_dir']} ──")
    for k, v in cfg.items():
        if k != "_exp_dir" and v:
            marker = " (default)" if v == DEFAULTS.get(k) else ""
            print(f"  {k:<30} = {v}{marker}")
    print()