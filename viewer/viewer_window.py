"""
viewer_window.py — Open3D-GUI window for picking + measuring on a PLY.

UX:
  - Mouse rotates / zooms / pans the scene normally.
  - SHIFT + Left-click picks a 3D point on the visible surface.
  - First pick = A (green sphere), second pick = B (red sphere).
  - Distance is computed in the active mode (Free or Plane).
  - Save Measurement freezes the pair into the list (and draws a yellow
    line + label). Clear Picks discards the in-progress pair.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
from open3d.visualization import gui, rendering

from measure import Measurement, MeasurementSet, plane_measure


HINT = "Shift + Left-Click: pick a point on the surface"

COLOR_A = [0.10, 0.85, 0.30]      # green sphere for first pick
COLOR_B = [0.95, 0.25, 0.25]      # red sphere for second pick
COLOR_LINE_LIVE = [1.0, 0.9, 0.2] # yellow: current unsaved measurement
COLOR_LINE_SAVED = [0.4, 0.8, 1.0]# cyan: saved measurements


class ViewerWindow:
    def __init__(self, ply_path: Path, title: str = "HVAC Measure"):
        self.ply_path = Path(ply_path).resolve()
        self.json_path = self.ply_path.with_name(
            self.ply_path.stem + "_measurements.json"
        )
        self._labels: dict = {}

        self.window = gui.Application.instance.create_window(title, 1400, 900)
        self.window.set_on_layout(self._on_layout)

        # ── Load point cloud ────────────────────────────────────────────────
        print(f"Loading {self.ply_path} ...")
        self.pcd = o3d.io.read_point_cloud(str(self.ply_path))
        n = len(self.pcd.points)
        if n == 0:
            raise RuntimeError(f"Point cloud is empty: {self.ply_path}")
        bbox = self.pcd.get_axis_aligned_bounding_box()
        extent = bbox.get_extent()
        self.bbox_diag = float(np.linalg.norm(extent))
        # Marker sphere radius scaled to scene size (cap at ~5 cm).
        self.marker_radius = float(min(0.05, max(0.015, self.bbox_diag * 0.0025)))
        print(f"  {n:,} points,  extent={extent},  diag={self.bbox_diag:.2f}m")

        # Cache homogeneous points for projection-based picking. We avoid
        # render_to_depth_image() because Open3D's depth-readback temporarily
        # rebinds the framebuffer, which causes a visible black flash.
        pts_f32 = np.asarray(self.pcd.points, dtype=np.float32)
        ones = np.ones((pts_f32.shape[0], 1), dtype=np.float32)
        self._pts_hom = np.hstack([pts_f32, ones])      # (N, 4) float32

        # ── Scene widget ────────────────────────────────────────────────────
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.08, 0.09, 0.13, 1.0])
        self.scene_widget.scene.show_axes(False)
        self.scene_widget.set_on_mouse(self._on_mouse)

        cloud_mat = rendering.MaterialRecord()
        cloud_mat.shader = "defaultUnlit"
        cloud_mat.point_size = 2.0
        self.scene_widget.scene.add_geometry("cloud", self.pcd, cloud_mat)
        self.scene_widget.setup_camera(60.0, bbox, bbox.get_center())

        # ── Right-side control panel ────────────────────────────────────────
        em = self.window.theme.font_size
        self.panel = gui.Vert(0.5 * em, gui.Margins(0.5 * em, 0.5 * em,
                                                    0.5 * em, 0.5 * em))

        # Header
        title_lbl = gui.Label("HVAC Measure")
        title_lbl.text_color = gui.Color(0.9, 0.9, 1.0)
        self.panel.add_child(title_lbl)
        self.panel.add_child(gui.Label(f"File: {self.ply_path.name}"))
        self.panel.add_child(gui.Label(
            f"Points: {n:,}    Diag: {self.bbox_diag:.2f} m"))
        self.panel.add_child(gui.Label("Units: metres"))
        self.panel.add_fixed(0.4 * em)

        # Mode selector
        mode_row = gui.Horiz(0.4 * em)
        mode_row.add_child(gui.Label("Mode:"))
        self.mode_free = gui.RadioButton(gui.RadioButton.HORIZ)
        self.mode_free.set_items(["Free", "Plane (snap)"])
        self.mode_free.selected_index = 1   # default to Plane (the useful one)
        self.mode_free.set_on_selection_changed(self._on_mode_changed)
        mode_row.add_child(self.mode_free)
        self.panel.add_child(mode_row)

        # Plane radius input
        radius_row = gui.Horiz(0.4 * em)
        radius_row.add_child(gui.Label("Plane radius (m):"))
        self.radius_input = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.radius_input.set_limits(0.05, 5.0)
        self.radius_input.double_value = 0.35
        radius_row.add_child(self.radius_input)
        self.panel.add_child(radius_row)
        self.panel.add_fixed(0.4 * em)

        # Live pick info
        self.info_a = gui.Label("Point A: —")
        self.info_b = gui.Label("Point B: —")
        self.info_dist = gui.Label("Distance: —")
        self.info_extra = gui.Label("")
        self.info_extra.text_color = gui.Color(0.7, 0.7, 0.7)
        for lbl in (self.info_a, self.info_b, self.info_dist, self.info_extra):
            self.panel.add_child(lbl)
        self.panel.add_fixed(0.4 * em)

        # Action buttons row 1
        btn_row1 = gui.Horiz(0.4 * em)
        self.btn_save = gui.Button("Save measurement")
        self.btn_save.set_on_clicked(self._on_save_clicked)
        self.btn_clear = gui.Button("Clear picks")
        self.btn_clear.set_on_clicked(self._on_clear_clicked)
        btn_row1.add_child(self.btn_save)
        btn_row1.add_child(self.btn_clear)
        self.panel.add_child(btn_row1)
        self.panel.add_fixed(0.4 * em)

        # Measurement list
        self.panel.add_child(gui.Label("Saved measurements:"))
        self.list_view = gui.ListView()
        self.list_view.set_on_selection_changed(self._on_list_selection)
        self.panel.add_child(self.list_view)

        btn_row2 = gui.Horiz(0.4 * em)
        self.btn_delete = gui.Button("Delete selected")
        self.btn_delete.set_on_clicked(self._on_delete_clicked)
        self.btn_export = gui.Button("Export JSON")
        self.btn_export.set_on_clicked(self._on_export_clicked)
        btn_row2.add_child(self.btn_delete)
        btn_row2.add_child(self.btn_export)
        self.panel.add_child(btn_row2)
        self.panel.add_fixed(0.4 * em)

        hint = gui.Label(HINT)
        hint.text_color = gui.Color(0.7, 0.9, 1.0)
        self.panel.add_child(hint)

        self.window.add_child(self.scene_widget)
        self.window.add_child(self.panel)

        # ── State ───────────────────────────────────────────────────────────
        self.pick_a: np.ndarray | None = None
        self.pick_b: np.ndarray | None = None
        self.live_distance: float | None = None
        self.live_plane_result: dict | None = None
        self.selected_id: int | None = None

        # Load any existing measurements next to the PLY.
        self.mset = MeasurementSet.load(self.json_path, str(self.ply_path))
        for m in self.mset.measurements:
            self._draw_saved_measurement(m)
        self._refresh_list()
        if self.mset.measurements:
            print(f"  Loaded {len(self.mset.measurements)} existing measurements"
                  f" from {self.json_path.name}")

    # ── Layout ──────────────────────────────────────────────────────────────
    def _on_layout(self, layout_context):
        r = self.window.content_rect
        panel_width = 22 * self.window.theme.font_size
        self.scene_widget.frame = gui.Rect(r.x, r.y,
                                           r.width - panel_width, r.height)
        self.panel.frame = gui.Rect(r.get_right() - panel_width, r.y,
                                    panel_width, r.height)

    # ── Picking ─────────────────────────────────────────────────────────────
    def _on_mouse(self, event):
        is_pick = (
            event.type == gui.MouseEvent.Type.BUTTON_DOWN
            and event.is_modifier_down(gui.KeyModifier.SHIFT)
            and event.is_button_down(gui.MouseButton.LEFT)
        )
        if not is_pick:
            return gui.SceneWidget.EventCallbackResult.IGNORED

        # event.x/y are window-coords; convert to widget-local pixel coords.
        x_w = float(event.x - self.scene_widget.frame.x)
        y_w = float(event.y - self.scene_widget.frame.y)
        frame_w = self.scene_widget.frame.width
        frame_h = self.scene_widget.frame.height

        if x_w < 0 or y_w < 0 or x_w >= frame_w or y_w >= frame_h:
            return gui.SceneWidget.EventCallbackResult.IGNORED

        picked = self._project_pick(x_w, y_w, frame_w, frame_h)
        if picked is not None:
            self._on_pick(picked)
        return gui.SceneWidget.EventCallbackResult.CONSUMED

    def _project_pick(self, click_x: float, click_y: float,
                       frame_w: int, frame_h: int,
                       pixel_radius: float = 8.0) -> np.ndarray | None:
        """
        Project every cached point to screen space, find points within
        `pixel_radius` of the click, and return the one closest to the camera.

        This replaces render_to_depth_image() to avoid the framebuffer-rebind
        flash. Costs ~50 ms per click for ~3M points; visually instant.
        """
        cam = self.scene_widget.scene.camera
        view = np.asarray(cam.get_view_matrix(), dtype=np.float32)
        proj = np.asarray(cam.get_projection_matrix(), dtype=np.float32)
        vp = proj @ view                                 # (4, 4)

        clip = self._pts_hom @ vp.T                      # (N, 4)
        w = clip[:, 3]
        in_front = w > 1e-6
        if not np.any(in_front):
            return None

        inv_w = 1.0 / w[in_front]
        ndc_x = clip[in_front, 0] * inv_w
        ndc_y = clip[in_front, 1] * inv_w
        ndc_z = clip[in_front, 2] * inv_w                # for depth ordering

        # NDC ([-1, 1]) → pixel coords. Y flipped (NDC up = +1, pixel up = 0).
        u = (ndc_x + 1.0) * 0.5 * frame_w
        v = (1.0 - ndc_y) * 0.5 * frame_h

        on_screen = (u >= 0) & (u < frame_w) & (v >= 0) & (v < frame_h) \
                    & (ndc_z >= -1.0) & (ndc_z <= 1.0)
        if not np.any(on_screen):
            return None

        u_o = u[on_screen]
        v_o = v[on_screen]
        z_o = ndc_z[on_screen]
        idx_in_front = np.where(in_front)[0]
        idx_on_screen = idx_in_front[on_screen]

        pixel_dist = np.hypot(u_o - click_x, v_o - click_y)
        near = pixel_dist < pixel_radius
        if not np.any(near):
            # Widen once if click misses every point (sparse cloud near edge).
            near = pixel_dist < (pixel_radius * 3.0)
            if not np.any(near):
                return None

        cand_idx = idx_on_screen[near]
        cand_z   = z_o[near]
        winner = cand_idx[int(np.argmin(cand_z))]
        # Return original (unhomogenized) point as float64 for downstream math.
        return self._pts_hom[winner, :3].astype(np.float64)

    def _on_pick(self, p: np.ndarray):
        # Cycle: empty -> A -> A+B -> (next click resets to A)
        if self.pick_a is None:
            self.pick_a = p
            self._draw_marker("pick_a", p, COLOR_A)
            self.info_a.text = f"Point A: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
            self.info_b.text = "Point B: —"
            self.info_dist.text = "Distance: —"
            self.info_extra.text = ""
            self.pick_b = None
            self._remove_geometry("pick_b")
            self._remove_geometry("line_live")
            self._remove_label("label_live")
        elif self.pick_b is None:
            self.pick_b = p
            self._draw_marker("pick_b", p, COLOR_B)
            self.info_b.text = f"Point B: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
            self._update_live_measurement()
        else:
            # Restart: treat as new A
            self._remove_geometry("pick_a")
            self._remove_geometry("pick_b")
            self._remove_geometry("line_live")
            self._remove_label("label_live")
            self.pick_b = None
            self.pick_a = p
            self._draw_marker("pick_a", p, COLOR_A)
            self.info_a.text = f"Point A: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
            self.info_b.text = "Point B: —"
            self.info_dist.text = "Distance: —"
            self.info_extra.text = ""
        self.window.set_needs_layout()
        self.window.post_redraw()

    # ── Live measurement (between current A and B, not yet saved) ───────────
    def _update_live_measurement(self):
        if self.pick_a is None or self.pick_b is None:
            return
        mode = self._current_mode()
        a, b = self.pick_a, self.pick_b
        if mode == "free":
            dist = float(np.linalg.norm(a - b))
            self.live_distance = dist
            self.live_plane_result = None
            self.info_dist.text = f"Distance (free): {dist:.4f} m"
            self.info_extra.text = ""
            self._draw_line("line_live", a, b, COLOR_LINE_LIVE)
            self._set_label("label_live", (a + b) / 2.0,
                            f"{dist:.3f} m")
        else:
            res = plane_measure(self.pcd, a, b,
                                radius=float(self.radius_input.double_value))
            self.live_plane_result = res
            self.live_distance = res["distance"]
            self.info_dist.text = f"Distance (plane): {res['distance']:.4f} m"
            extra = ""
            if res.get("fallback"):
                extra = f"⚠ plane fit failed → free distance"
            else:
                extra = (f"residual A={res['residual_a']*1000:.0f}mm  "
                         f"B={res['residual_b']*1000:.0f}mm  "
                         f"({res['n_inliers']} inliers)")
            self.info_extra.text = extra
            # Draw line between PROJECTED points (the actual measurement),
            # plus small markers at the originals if you want to compare.
            a_proj = np.array(res["p_a_proj"])
            b_proj = np.array(res["p_b_proj"])
            self._draw_line("line_live", a_proj, b_proj, COLOR_LINE_LIVE)
            self._set_label("label_live", (a_proj + b_proj) / 2.0,
                            f"{res['distance']:.3f} m")

    def _on_mode_changed(self, _idx):
        if self.pick_a is not None and self.pick_b is not None:
            self._update_live_measurement()

    def _current_mode(self) -> str:
        return "free" if self.mode_free.selected_index == 0 else "plane"

    # ── Save / Clear / Delete / Export ──────────────────────────────────────
    def _on_save_clicked(self):
        if self.pick_a is None or self.pick_b is None or self.live_distance is None:
            return
        mid = self.mset.next_id()
        mode = self._current_mode()
        m = Measurement(
            id=mid,
            mode=mode,
            point_a=self.pick_a.tolist(),
            point_b=self.pick_b.tolist(),
            distance=float(self.live_distance),
            timestamp=datetime.now().isoformat(timespec="seconds"),
        )
        if mode == "plane" and self.live_plane_result is not None:
            r = self.live_plane_result
            m.plane_normal = r.get("plane_normal")
            m.plane_offset = r.get("plane_offset")
            m.point_a_proj = r.get("p_a_proj")
            m.point_b_proj = r.get("p_b_proj")
            m.residual_a = r.get("residual_a")
            m.residual_b = r.get("residual_b")
            m.fallback = r.get("fallback")
        self.mset.add(m)
        self._draw_saved_measurement(m)
        self._refresh_list()
        self._clear_picks(redraw=True)
        # Auto-save to JSON on every change.
        self.mset.save(self.json_path)

    def _on_clear_clicked(self):
        self._clear_picks(redraw=True)

    def _clear_picks(self, redraw=False):
        self.pick_a = None
        self.pick_b = None
        self.live_distance = None
        self.live_plane_result = None
        self._remove_geometry("pick_a")
        self._remove_geometry("pick_b")
        self._remove_geometry("line_live")
        self._remove_label("label_live")
        self.info_a.text = "Point A: —"
        self.info_b.text = "Point B: —"
        self.info_dist.text = "Distance: —"
        self.info_extra.text = ""
        if redraw:
            self.window.post_redraw()

    def _on_delete_clicked(self):
        if self.selected_id is None:
            return
        self._remove_geometry(f"saved_line_{self.selected_id}")
        self._remove_geometry(f"saved_a_{self.selected_id}")
        self._remove_geometry(f"saved_b_{self.selected_id}")
        self._remove_label(f"saved_label_{self.selected_id}")
        self.mset.remove(self.selected_id)
        self.selected_id = None
        self._refresh_list()
        self.mset.save(self.json_path)
        self.window.post_redraw()

    def _on_export_clicked(self):
        self.mset.save(self.json_path)
        print(f"Saved → {self.json_path}")

    def _on_list_selection(self, item_text, is_double_click):
        # Item text format: "M{id}: ...". Parse id.
        try:
            mid = int(item_text.split(":")[0].lstrip("M").strip())
        except (ValueError, IndexError):
            return
        self.selected_id = mid

    # ── List rendering ──────────────────────────────────────────────────────
    def _refresh_list(self):
        items = []
        for m in self.mset.measurements:
            tag = "P" if m.mode == "plane" else "F"
            warn = " ⚠" if m.fallback else ""
            items.append(f"M{m.id} [{tag}]: {m.distance:.3f} m{warn}")
        self.list_view.set_items(items)

    # ── Geometry helpers ────────────────────────────────────────────────────
    def _draw_marker(self, name: str, p: np.ndarray, color: list):
        self._remove_geometry(name)
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=self.marker_radius)
        sphere.translate(p)
        sphere.paint_uniform_color(color)
        sphere.compute_vertex_normals()
        mat = rendering.MaterialRecord()
        mat.shader = "defaultLit"
        self.scene_widget.scene.add_geometry(name, sphere, mat)

    def _draw_line(self, name: str, a: np.ndarray, b: np.ndarray, color: list,
                   width: float = 3.0):
        self._remove_geometry(name)
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector([a, b])
        ls.lines = o3d.utility.Vector2iVector([[0, 1]])
        ls.colors = o3d.utility.Vector3dVector([color])
        mat = rendering.MaterialRecord()
        mat.shader = "unlitLine"
        mat.line_width = width
        self.scene_widget.scene.add_geometry(name, ls, mat)

    def _set_label(self, name: str, p: np.ndarray, text: str):
        self._remove_label(name)
        lbl = self.scene_widget.add_3d_label(p, text)
        lbl.color = gui.Color(1.0, 1.0, 0.6)
        self._labels[name] = lbl

    def _remove_label(self, name: str):
        lbl = self._labels.pop(name, None)
        if lbl is not None:
            self.scene_widget.remove_3d_label(lbl)

    def _remove_geometry(self, name: str):
        if self.scene_widget.scene.has_geometry(name):
            self.scene_widget.scene.remove_geometry(name)

    def _draw_saved_measurement(self, m: Measurement):
        a = np.array(m.point_a)
        b = np.array(m.point_b)
        if m.mode == "plane" and m.point_a_proj is not None and m.point_b_proj is not None:
            a_draw = np.array(m.point_a_proj)
            b_draw = np.array(m.point_b_proj)
        else:
            a_draw, b_draw = a, b
        self._draw_marker(f"saved_a_{m.id}", a_draw, COLOR_A)
        self._draw_marker(f"saved_b_{m.id}", b_draw, COLOR_B)
        self._draw_line(f"saved_line_{m.id}", a_draw, b_draw, COLOR_LINE_SAVED,
                        width=4.0)
        self._set_label(f"saved_label_{m.id}", (a_draw + b_draw) / 2.0,
                        f"M{m.id}: {m.distance:.3f} m")

