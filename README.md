# IML HVAC Duct Mapping

Turn duct-inspection capture from an OAK-D Lite (stereo + IMU, carried on a Jetson) into
a metric, gravity-aligned, stitched 3D point cloud of the duct interior, then measure
cross-sections and bends from it.

Built at the AIoT Garage, Metropolia University of Applied Sciences with IML-ILMASTOINTIMITTAUS LIND OY.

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

## Setting up the environment

There are two ways to get a working backend, for two kinds of machine.

### Docker (NVIDIA GPU, recommended for reproducible runs)

`mast3r_da3_lab.Dockerfile` is **self-contained**: it clones MASt3R and DA3 at pinned
commits, applies our IMU rotation-prior patch to MASt3R, installs every dependency, and
bakes in the MASt3R checkpoint. Clone this repo and build — no local `third_party/` is
needed.

```bash
docker build -f mast3r_da3_lab.Dockerfile -t iml-hvac-mapping .
docker run --gpus all -it -v /path/to/data:/data iml-hvac-mapping
```

Requires an NVIDIA GPU + nvidia-container-toolkit (MASt3R and DA3 are CUDA-only; the
image will not run on a Mac). DA3 weights are pulled from Hugging Face on first use.

To save everyone the build, push the image once to the registry and have others pull it:

```bash
docker pull ghcr.io/ai-skaalaajat/iml-hvac-mapping:latest
docker run --gpus all -it -v /path/to/data:/data ghcr.io/ai-skaalaajat/iml-hvac-mapping:latest
```

The IMU rotation prior is baked in but inert by default; enable it per run with
`-e MY_IMU=1 -e MY_IMU_EXP=<seg exp dir> -e MY_IMU_RIC=<R_ic.npy>` (the IMU→camera
extrinsic is mandatory). See `algorithms.md` for what it does.

### Conda (macOS / any machine without an NVIDIA GPU)

The pipeline also runs natively on CPU/MPS — this is the macOS path. It builds on two
upstream models; set each up in its own conda environment by following that project's own
installation instructions, at the commit this project pins. Clone both into a
`third_party/` folder next to the repository (or point `MAST3R_ROOT` / `DA3_ROOT` at your
checkouts):

- **MASt3R** — [naver/mast3r](https://github.com/naver/mast3r) `@ f5209af` → the `mast3r`
  environment (also used for Open3D, fusion, back-projection, and stitching). After
  installing, apply `docker/mast3r-imu-prior.patch` to it to enable the IMU rotation prior
  (see [`script/my_imu.py`](script/my_imu.py)).
- **Depth Anything 3** — [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)
  `@ 2c21ea8` → the `da3` environment (DA3 depth only; prefix runs with
  `KMP_DUPLICATE_LIB_OK=TRUE` on macOS). We drop `xformers` from its `pyproject.toml`
  (installed separately / problematic on macOS); see `docker/da3-no-xformers.patch`.

The two environments are kept separate because MASt3R and DA3 pin conflicting torch/numpy
versions. Jetson-side capture uses its own `.venv`; see `pipeline.md`.

## Getting started

Read `pipeline.md`: it walks through capture, segmentation, pose estimation, depth,
fusion, back-projection, and stitching, with the exact commands and the check to make at
each step. For the "why this number / what does this step compute" questions, see
`algorithms.md`.
