"""
GelSight-like 2D speckle on FEM gel pad top (mesh-bound, not 3D scene render).

Uses SAPCoupler so rigid ball actually contacts and deforms the pad.

Run (side-by-side MP4): uv run python examples/basic/soft_soft_contact_visual_g.py
Run (3D viewer):       uv run python examples/basic/soft_soft_contact_visual_g.py -v
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import genesis as gs
import numpy as np
from genesis.utils.misc import tensor_to_array
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import map_coordinates

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OUT_MP4 = Path("output/gelsight_roll.mp4")
VIDEO_FPS = 15.0
PANEL_RES = 256

PAD_SIZE = (0.10, 0.10, 0.006)
PAD_CENTER = (0.0, 0.0, PAD_SIZE[2] / 2)
PAD_TOP_Z = PAD_CENTER[2] + PAD_SIZE[2] / 2
INDENTER_RADIUS = 0.030
PAD_MAXVOLUME = 2.5e-7
REST_Z = PAD_TOP_Z + INDENTER_RADIUS + 0.020
# Roll demo: pad settles, then ball placed on edge and given rolling velocity.
ROLL_START_SEC = 5.0
ROLL_FROM_XY = (-0.018, -0.018)
ROLL_TO_XY = (0.018, 0.018)
ROLL_SPEED = 0.035


def _fix_pad_bottom(gel_pad, rest_pos: np.ndarray) -> int:
    z_bot = rest_pos[:, 2].min()
    bottom_idx = np.where(rest_pos[:, 2] <= z_bot + 1e-4)[0].astype(np.int32)
    gel_pad.set_vertex_constraints(
        verts_idx_local=bottom_idx,
        target_poss=rest_pos[bottom_idx],
    )
    return len(bottom_idx)


def _ball_on_pad_z() -> float:
    return PAD_TOP_Z + INDENTER_RADIUS


def _arm_ball_roll(ball) -> None:
    """Place ball on pad edge and set no-slip rolling velocity toward target."""
    start_xy = np.array(ROLL_FROM_XY, dtype=np.float64)
    end_xy = np.array(ROLL_TO_XY, dtype=np.float64)
    delta = end_xy - start_xy
    direction = delta / (np.linalg.norm(delta) + 1e-12)
    v_xy = ROLL_SPEED * direction
    pos = (float(start_xy[0]), float(start_xy[1]), _ball_on_pad_z())
    ball.set_pos(pos, zero_velocity=True)
    r = INDENTER_RADIUS
    ball.set_dofs_velocity(
        [
            float(v_xy[0]),
            float(v_xy[1]),
            0.0,
            float(v_xy[1] / r),
            float(-v_xy[0] / r),
            0.0,
        ]
    )


def _update_ball(ball, step: int, sim_hz: int) -> None:
    roll_start = int(ROLL_START_SEC * sim_hz)
    if step < roll_start:
        ball.set_pos((0.0, 0.0, REST_Z), zero_velocity=True)
    elif step == roll_start:
        _arm_ball_roll(ball)


@dataclass
class PadTopSurface:
    top_tris: np.ndarray
    vert_uv: np.ndarray
    xy_bounds: tuple[float, float, float, float]
    top_vert_idx: np.ndarray
    corner_idx: tuple[int, int, int, int]


@dataclass
class SpeckleWarper:
    rest_img: np.ndarray
    panel_u: np.ndarray
    panel_v: np.ndarray
    vert_uv_top: np.ndarray
    width: float
    height: float
    interp_du: LinearNDInterpolator
    interp_dv: LinearNDInterpolator

    def warp(
        self, pos: np.ndarray, rest_pos: np.ndarray, surf: PadTopSurface
    ) -> np.ndarray:
        du_uv = self.interp_du(self.panel_u, self.panel_v) / self.width
        dv_uv = self.interp_dv(self.panel_u, self.panel_v) / self.height
        src_u = self.panel_u - du_uv
        src_v = self.panel_v - dv_uv
        src_px = src_u * (PANEL_RES - 1)
        src_py = (1.0 - src_v) * (PANEL_RES - 1)
        coords = np.stack([src_py, src_px])
        warped = np.empty((PANEL_RES, PANEL_RES, 3), dtype=np.float64)
        for ch in range(3):
            warped[:, :, ch] = map_coordinates(
                self.rest_img[:, :, ch].astype(np.float64),
                coords,
                order=1,
                mode="constant",
                cval=218.0,
            )
        return np.clip(warped, 0, 255).astype(np.uint8)


def _find_top_corners(
    rest_pos: np.ndarray, top_idx: np.ndarray
) -> tuple[int, int, int, int]:
    xy = rest_pos[top_idx, :2]
    xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
    ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
    corners = []
    for cx, cy in ((xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax)):
        d = (xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2
        corners.append(int(top_idx[int(np.argmin(d))]))
    return tuple(corners)


def _corner_pinned_disp(
    pos: np.ndarray, rest_pos: np.ndarray, surf: PadTopSurface
) -> tuple[np.ndarray, np.ndarray]:
    """Remove top-face rigid translation/tilt in plane; corners stay fixed in the panel."""
    top_idx = surf.top_vert_idx
    disp = pos[top_idx, :2] - rest_pos[top_idx, :2]
    uv = surf.vert_uv[top_idx]
    cidx = surf.corner_idx
    d_corners = np.zeros((4, 2))
    idx_map = {int(vi): i for i, vi in enumerate(top_idx)}
    for i, ci in enumerate(cidx):
        d_corners[i] = disp[idx_map[ci]]
    rel = disp.copy()
    for i, vi in enumerate(top_idx):
        u, v = uv[i]
        d_rigid = (
            (1.0 - u) * (1.0 - v) * d_corners[0]
            + u * (1.0 - v) * d_corners[1]
            + (1.0 - u) * v * d_corners[2]
            + u * v * d_corners[3]
        )
        rel[i] = disp[i] - d_rigid
    return rel[:, 0], rel[:, 1]


def _make_speckle_texture(size: int = 512, n_dots: int = 18000) -> np.ndarray:
    rng = np.random.default_rng(42)
    tex = np.full((size, size, 3), 218, dtype=np.uint8)
    xs = rng.integers(1, size - 1, n_dots)
    ys = rng.integers(1, size - 1, n_dots)
    shades = rng.integers(10, 75, size=(n_dots, 3), dtype=np.uint8)
    tex[ys, xs] = shades
    return tex


def _save_texture(tex: np.ndarray, path: Path) -> None:
    try:
        import imageio.v3 as iio

        iio.imwrite(path, tex)
    except ImportError:
        from PIL import Image

        Image.fromarray(tex).save(path)


def _fem_positions(entity) -> np.ndarray:
    pos = tensor_to_array(entity.get_state().pos, dtype=np.float64)
    return pos[0] if pos.ndim == 3 else pos


def _barycentric_2d(p: np.ndarray, tri_xy: np.ndarray) -> np.ndarray | None:
    v0, v1, v2 = tri_xy
    denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
    if abs(denom) < 1e-14:
        return None
    w0 = ((v1[1] - v2[1]) * (p[0] - v2[0]) + (v2[0] - v1[0]) * (p[1] - v2[1])) / denom
    w1 = ((v2[1] - v0[1]) * (p[0] - v2[0]) + (v0[0] - v2[0]) * (p[1] - v2[1])) / denom
    w2 = 1.0 - w0 - w1
    return np.array([w0, w1, w2], dtype=np.float64)


def _sample_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = texture.shape[:2]
    ti = int(np.clip(uv[0] * (w - 1), 0, w - 1))
    tj = int(np.clip(uv[1] * (h - 1), 0, h - 1))
    return texture[tj, ti]


def _build_pad_top(rest_pos: np.ndarray, tris: np.ndarray) -> PadTopSurface:
    z_top = rest_pos[:, 2].max()
    z_eps = 0.05 * (rest_pos[:, 2].max() - rest_pos[:, 2].min() + 1e-9)
    top_tris = tris[np.all(rest_pos[tris, 2] >= z_top - z_eps, axis=1)]
    if len(top_tris) == 0:
        gs.raise_exception("No pad top triangles.")
    xmin, xmax = rest_pos[:, 0].min(), rest_pos[:, 0].max()
    ymin, ymax = rest_pos[:, 1].min(), rest_pos[:, 1].max()
    vert_uv = np.zeros((len(rest_pos), 2))
    vert_uv[:, 0] = (rest_pos[:, 0] - xmin) / (xmax - xmin + 1e-12)
    vert_uv[:, 1] = (rest_pos[:, 1] - ymin) / (ymax - ymin + 1e-12)
    top_vert_idx = np.unique(top_tris.ravel())
    corner_idx = _find_top_corners(rest_pos, top_vert_idx)
    return PadTopSurface(
        top_tris=top_tris,
        vert_uv=vert_uv,
        xy_bounds=(xmin, xmax, ymin, ymax),
        top_vert_idx=top_vert_idx,
        corner_idx=corner_idx,
    )


def _rasterize_speckle_rest(
    surf: PadTopSurface,
    texture: np.ndarray,
) -> np.ndarray:
    """Rest speckle in fixed UV square (panel corners = pad top corners)."""
    img = np.full((PANEL_RES, PANEL_RES, 3), 218, dtype=np.uint8)
    for tri in surf.top_tris:
        tri_uv = surf.vert_uv[tri]
        pix = np.stack(
            [
                np.array(
                    [
                        tri_uv[i, 0] * (PANEL_RES - 1),
                        (1.0 - tri_uv[i, 1]) * (PANEL_RES - 1),
                    ]
                )
                for i in range(3)
            ]
        )
        px_min = max(int(np.floor(pix[:, 0].min())) - 1, 0)
        px_max = min(int(np.ceil(pix[:, 0].max())) + 2, PANEL_RES)
        py_min = max(int(np.floor(pix[:, 1].min())) - 1, 0)
        py_max = min(int(np.ceil(pix[:, 1].max())) + 2, PANEL_RES)
        for py_i in range(py_min, py_max):
            for px_i in range(px_min, px_max):
                pu = px_i / (PANEL_RES - 1)
                pv = 1.0 - py_i / (PANEL_RES - 1)
                w = _barycentric_2d(np.array([pu, pv]), tri_uv)
                if w is None or w.min() < -1e-5 or w.max() > 1.0 + 1e-5:
                    continue
                img[py_i, px_i] = _sample_texture(texture, w @ tri_uv)
    return img


def _build_warper(surf: PadTopSurface, rest_img: np.ndarray) -> SpeckleWarper:
    xmin, xmax, ymin, ymax = surf.xy_bounds
    yy, xx = np.mgrid[0:PANEL_RES, 0:PANEL_RES]
    panel_u = xx / (PANEL_RES - 1)
    panel_v = 1.0 - yy / (PANEL_RES - 1)
    vert_uv_top = surf.vert_uv[surf.top_vert_idx]
    zero = np.zeros(len(surf.top_vert_idx))
    return SpeckleWarper(
        rest_img=rest_img,
        panel_u=panel_u,
        panel_v=panel_v,
        vert_uv_top=vert_uv_top,
        width=xmax - xmin,
        height=ymax - ymin,
        interp_du=LinearNDInterpolator(vert_uv_top, zero, fill_value=0.0),
        interp_dv=LinearNDInterpolator(vert_uv_top, zero, fill_value=0.0),
    )


def _update_warper(
    warper: SpeckleWarper, pos: np.ndarray, rest_pos: np.ndarray, surf: PadTopSurface
) -> None:
    du, dv = _corner_pinned_disp(pos, rest_pos, surf)
    warper.interp_du = LinearNDInterpolator(warper.vert_uv_top, du, fill_value=0.0)
    warper.interp_dv = LinearNDInterpolator(warper.vert_uv_top, dv, fill_value=0.0)


def _to_uint8_rgb(rgb) -> np.ndarray:
    arr = tensor_to_array(rgb)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = (
            arr.astype(np.float64) * 255.0
            if arr.max() <= 1.0
            else arr.astype(np.float64)
        ).clip(0, 255)
        arr = arr.astype(np.uint8)
    return arr


def _compose_frame(rgb_3d: np.ndarray, speckle: np.ndarray) -> np.ndarray:
    left = _to_uint8_rgb(rgb_3d)
    if left.shape[0] != PANEL_RES or left.shape[1] != PANEL_RES:
        ys = np.linspace(0, left.shape[0] - 1, PANEL_RES).round().astype(np.intp)
        xs = np.linspace(0, left.shape[1] - 1, PANEL_RES).round().astype(np.intp)
        left = left[np.ix_(ys, xs)]
    return np.concatenate([left, speckle], axis=1)


def _write_mp4(out_path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        print("No frames captured; skipping MP4.")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
    except ImportError as e:
        gs.raise_exception(f"imageio required for MP4 export: {e}")
    try:
        writer = imageio.get_writer(str(out_path), fps=float(fps), codec="libx264")
    except Exception:
        writer = imageio.get_writer(str(out_path), fps=float(fps))
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    print(f"Wrote {len(frames)} frames @ {fps:.0f} fps -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Requires a GPU supporting float64 (not Apple Metal)",
    )
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    gs.init(
        backend=gs.gpu if args.gpu else gs.cpu,
        precision="64",
        logging_level="info",
    )

    speckle = _make_speckle_texture()
    with tempfile.TemporaryDirectory() as tmp:
        tex_path = Path(tmp) / "speckle.png"
        _save_texture(speckle, tex_path)
        tex_surface = gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(image_path=str(tex_path)),
            vis_mode="visual",
            smooth=True,
        )

        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=1.0 / 60,
                substeps=2,
                gravity=(0.0, 0.0, -9.81),
                requires_grad=False,
            ),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False),
            fem_options=gs.options.FEMOptions(
                use_implicit_solver=True,
                pcg_threshold=1e-8,
                n_pcg_iterations=120,
                enable_vertex_constraints=True,
                damping_alpha=1.0,
                damping_beta=5e-3,
            ),
            coupler_options=gs.options.SAPCouplerOptions(
                enable_rigid_fem_contact=True,
                pcg_threshold=1e-8,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.18, -0.18, 0.10),
                camera_lookat=(0.0, 0.0, 0.018),
                refresh_rate=60,
            ),
            show_viewer=args.vis,
        )

        gel_pad = scene.add_entity(
            morph=gs.morphs.Box(
                size=PAD_SIZE,
                pos=PAD_CENTER,
                nobisect=False,
                maxvolume=PAD_MAXVOLUME,
            ),
            material=gs.materials.FEM.Elastic(
                E=3.5e4,
                nu=0.45,
                rho=1000.0,
                model="linear_corotated",
                friction_mu=0.6,
            ),
            surface=tex_surface,
        )

        ball = scene.add_entity(
            morph=gs.morphs.Sphere(radius=INDENTER_RADIUS, pos=(0.0, 0.0, REST_Z)),
            material=gs.materials.Rigid(rho=600.0, friction=0.6, coup_friction=0.6),
            surface=gs.surfaces.Default(
                color=(0.92, 0.48, 0.32, 1.0), vis_mode="visual"
            ),
        )

        cam = scene.add_camera(
            res=(PANEL_RES, PANEL_RES),
            pos=(0.18, -0.18, 0.10),
            lookat=(0.0, 0.0, 0.018),
            fov=40,
            GUI=False,
        )

        scene.build(n_envs=0)

        rest_pos = tensor_to_array(gel_pad.init_positions, dtype=np.float64)
        n_fixed = _fix_pad_bottom(gel_pad, rest_pos)
        print(f"fixed bottom vertices={n_fixed}")
        tris = np.asarray(gel_pad.surface_triangles, dtype=np.int64)
        pad_top = _build_pad_top(rest_pos, tris)
        print(f"pad thickness={PAD_SIZE[2] * 1e3:.1f}mm  maxvolume={PAD_MAXVOLUME}")
        print(
            f"FEM pad vertices={gel_pad.n_vertices}, top tris={len(pad_top.top_tris)}"
        )

        print("Building rest speckle panel (once)...")
        rest_img = _rasterize_speckle_rest(pad_top, speckle)
        warper = _build_warper(pad_top, rest_img)

        sim_hz = 60
        horizon = int(args.seconds * sim_hz)
        frame_stride = max(1, int(round(sim_hz / VIDEO_FPS)))
        if "PYTEST_VERSION" in os.environ:
            horizon = 30
            frame_stride = 6

        frames: list[np.ndarray] = []
        rgb0, _, _, _ = cam.render(rgb=True, force_render=True)
        frames.append(_compose_frame(rgb0, warper.warp(rest_pos, rest_pos, pad_top)))

        print(
            f"\nSimulating {args.seconds:.0f}s: settle then roll "
            f"({ROLL_FROM_XY} -> {ROLL_TO_XY}) @ t={ROLL_START_SEC:.0f}s, "
            f"{VIDEO_FPS:.0f} fps\n"
        )

        for step in range(horizon):
            _update_ball(ball, step, sim_hz)
            scene.step()
            if (step + 1) % frame_stride != 0:
                continue
            pos = _fem_positions(gel_pad)
            _update_warper(warper, pos, rest_pos, pad_top)
            speckle = warper.warp(pos, rest_pos, pad_top)
            rgb, _, _, _ = cam.render(rgb=True, force_render=True)
            frames.append(_compose_frame(rgb, speckle))
            if step % (sim_hz * 2) == 0:
                d_xy = np.linalg.norm(
                    (pos - rest_pos)[pad_top.top_vert_idx, :2], axis=1
                ).max()
                print(
                    f"t={step / sim_hz:.1f}s  top_xy_disp={d_xy * 1e3:.2f}mm  frames={len(frames)}"
                )

    _write_mp4(OUT_MP4, frames, VIDEO_FPS)
    print("Done.")


if __name__ == "__main__":
    main()
