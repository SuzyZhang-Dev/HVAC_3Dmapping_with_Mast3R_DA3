# IML HVAC Duct Mapping

Turn duct-inspection capture from an OAK-D Lite (stereo + IMU, carried on a Jetson) into
a metric, gravity-aligned, stitched 3D point cloud of the duct interior, then measure
cross-sections and bends from it.

Built at the IML / AIoT Garage, Metropolia University.

## Pipeline at a glance

```
OAK-D capture (stereo + IMU)
  → MASt3R sparse global alignment for camera poses (IMU rotation prior at turns)
  → gravity alignment (Z = up, from the IMU)
  → Depth Anything 3 (DA3) dense depth
  → per-frame stereo + DA3 fusion (metric where stereo is valid, DA3 fills the rest)
  → back-projection to a dense point cloud
  → pose-anchored seam stitching of adjacent segments
  → measurement in the viewer
```

A second, preliminary path takes an ordinary video instead of the OAK-D (no stereo, no
IMU). See `pipeline.md`.

## Repository layout

| Path | What |
|---|---|
| `script/` | The backend pipeline: capture, poses, depth, fusion, back-projection, stitching, diagnostics |
| `script/jetson/` | On-device OAK-D capture API (FastAPI + mobile web UI) |
| `viewer/` | Open3D point-cloud viewer with plane-snap point picking and measurement |
| `pipeline.md` | Step-by-step how-to for running the pipeline end to end |
| `algorithms.md` | Math and algorithm reference for every non-trivial step |
| `mast3r_da3_lab.Dockerfile` | Lab backend image (MASt3R + DA3 + Open3D) |

## Environments

| Env | Used for |
|---|---|
| `mast3r` (conda) | MASt3R, Open3D, fusion, back-projection, stitching |
| `da3` (conda) | DA3 depth only (prefix with `KMP_DUPLICATE_LIB_OK=TRUE` on macOS) |
| `.venv` (Jetson) | On-device capture |

## Vendored dependencies

MASt3R and DA3 are vendored under a `third_party/` folder kept **outside this repo** (it
is large and gitignored). Place it next to the cloned repository folder, or point
`MAST3R_ROOT` / `DA3_ROOT` at your checkouts. The Docker image is built from the parent
directory that contains both this repository and `third_party/`.

## Getting started

Read `pipeline.md`: it walks through capture, segmentation, pose estimation, depth,
fusion, back-projection, and stitching, with the exact commands and the check to make at
each step. For the "why this number / what does this step compute" questions, see
`algorithms.md`.
