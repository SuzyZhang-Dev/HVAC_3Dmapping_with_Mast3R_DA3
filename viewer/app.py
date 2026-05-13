"""
HVAC Measure — Open3D-GUI point cloud measurement tool.

Usage:
    conda activate da3
    python HVAC_Mapping/viewer/app.py --ply path/to/dense_pointcloud.ply

If --ply is omitted, a file dialog appears at startup.

Controls:
    Shift + Left-Click       Pick a 3D point on the surface
    Mouse drag (no Shift)    Orbit / pan / zoom (Open3D defaults)
    Save measurement         Freezes current A→B pair into the list
    Clear picks              Discards current pair (does not affect saved)
"""

import argparse
import sys
from pathlib import Path

# Add this dir to sys.path so `from measure import ...` works when launched
# either as a script or with `python -m`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import open3d as o3d                                # noqa: E402
from open3d.visualization import gui                # noqa: E402

from viewer_window import ViewerWindow              # noqa: E402


def _pick_ply_via_dialog() -> Path | None:
    """Block on a native file dialog and return the chosen path or None."""
    gui.Application.instance.initialize()
    chosen: list[Path] = []

    dlg_window = gui.Application.instance.create_window("Open PLY", 0, 0)
    dlg = gui.FileDialog(gui.FileDialog.OPEN, "Choose a point cloud (.ply)",
                         dlg_window.theme)
    dlg.add_filter(".ply", "Polygon file format (.ply)")
    dlg.add_filter("", "All files")

    def _on_cancel():
        dlg_window.close()
        gui.Application.instance.quit()

    def _on_done(path):
        chosen.append(Path(path))
        dlg_window.close()
        gui.Application.instance.quit()

    dlg.set_on_cancel(_on_cancel)
    dlg.set_on_done(_on_done)
    dlg_window.show_dialog(dlg)
    gui.Application.instance.run()
    return chosen[0] if chosen else None


def main():
    parser = argparse.ArgumentParser(description="HVAC point cloud measurement tool.")
    parser.add_argument("--ply", type=str, default=None,
                        help="Path to a .ply point cloud. If omitted, a file "
                             "picker opens.")
    args = parser.parse_args()

    if args.ply is not None:
        ply_path = Path(args.ply).expanduser().resolve()
        if not ply_path.exists():
            print(f"[ERROR] PLY not found: {ply_path}", file=sys.stderr)
            sys.exit(1)
    else:
        ply_path = _pick_ply_via_dialog()
        if ply_path is None:
            print("No file chosen, exiting.")
            sys.exit(0)

    gui.Application.instance.initialize()
    ViewerWindow(ply_path)
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
