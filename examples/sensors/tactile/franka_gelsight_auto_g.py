"""
Franka left-finger GelSight-style speckle (FEM pad on probe footprint), auto grasp, MP4 out.

Probe footprint matches examples/sensors/tactile/franka_demo.py (PROBE_GRID_LO/HI).
No keyboard teleop; batch auto grasp. MP4: left=Genesis camera, right=left-finger speckle.

Run: uv run python examples/sensors/tactile/franka_gelsight_auto_g.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
from genesis.utils.misc import tensor_to_array
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import map_coordinates

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OUT_MP4 = Path(__file__).resolve().parent / "output" / "franka_gelsight_compare.mp4"
CAM_POS = (1.5, 0.0, 0.7)
CAM_LOOKAT = (0.2, 0.0, 0.1)
VIDEO_FPS = 15.0
PANEL_RES = 256

# Same scene / probe layout as franka_demo.py
OBJ_SIZE = 0.04
CUBE_INIT_XY = (0.6, 0.2)
SPHERE_INIT_XY = (0.4, -0.2)
ROBOT_INIT_HEIGHT = 0.18
PROBE_GRID_LO = (-0.006, 0.0, 0.04)
PROBE_GRID_HI = (0.008, 0.0, 0.05)
PROBE_NORMAL = (0.0, -1.0, 0.0)
EE_LINK = "hand"
LEFT_FINGER = "left_finger"

PAD_THICKNESS = 0.004
# Probe plane is y=0 in left_finger frame; gel extends along -Y (PROBE_NORMAL).
PAD_SIZE_LOCAL = (
    PROBE_GRID_HI[0] - PROBE_GRID_LO[0],
    PAD_THICKNESS,
    PROBE_GRID_HI[2] - PROBE_GRID_LO[2],
)
PAD_CENTER_LOCAL = (
    0.5 * (PROBE_GRID_LO[0] + PROBE_GRID_HI[0]),
    -0.5 * PAD_THICKNESS,
    0.5 * (PROBE_GRID_LO[2] + PROBE_GRID_HI[2]),
)
# Franka scene: rigid–FEM SAP overflows self-tet budget when gripper squeezes the pad.
# Pad follows finger via shell vertex constraints; sphere does not couple into FEM (speckle from internal FEM only).
FRANKA_ENABLE_RIGID_FEM_CONTACT = False
# Mesh density: scale soft_soft_contact_visual_g.py (10x10x0.6cm, 2.5e-7) by volume ratio.
_REF_PAD_SIZE = (0.10, 0.10, 0.006)
_REF_PAD_MAXVOLUME = 2.5e-7
_PAD_VOL = float(PAD_SIZE_LOCAL[0] * PAD_SIZE_LOCAL[1] * PAD_SIZE_LOCAL[2])
_REF_VOL = float(_REF_PAD_SIZE[0] * _REF_PAD_SIZE[1] * _REF_PAD_SIZE[2])
PAD_MAXVOLUME = _REF_PAD_MAXVOLUME * (_PAD_VOL / _REF_VOL)
PAD_FEM_E = 3.5e4
SPHERE_RADIUS = OBJ_SIZE / 2


@dataclass
class PadContactSurface:
    contact_tris: np.ndarray
    vert_uv: np.ndarray
    xz_bounds: tuple[float, float, float, float]
    contact_vert_idx: np.ndarray
    corner_idx: tuple[int, int, int, int]


@dataclass
class SpeckleWarper:
    rest_img: np.ndarray
    panel_u: np.ndarray
    panel_v: np.ndarray
    vert_uv_contact: np.ndarray
    width: float
    height: float
    interp_du: LinearNDInterpolator
    interp_dv: LinearNDInterpolator

    def warp(
        self, pos: np.ndarray, rest_pos: np.ndarray, surf: PadContactSurface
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


def _as_vec3(x) -> np.ndarray:
    return np.asarray(tensor_to_array(x), dtype=np.float64).reshape(-1)[:3]


def _as_quat(x) -> np.ndarray:
    q = np.asarray(tensor_to_array(x), dtype=np.float64).reshape(-1)[:4]
    if q.shape[0] != 4:
        gs.raise_exception(f"Expected quaternion (4,), got shape {q.shape}.")
    return q


def _finger_pose(franka, finger_link) -> tuple[np.ndarray, np.ndarray]:
    li = finger_link.idx_local
    pos = _as_vec3(franka.get_links_pos([li]))
    quat = _as_quat(franka.get_links_quat([li]))
    return pos, quat


def _local_to_world(
    points: np.ndarray, trans: np.ndarray, quat: np.ndarray
) -> np.ndarray:
    return np.asarray(gu.transform_by_trans_quat(points, trans, quat), dtype=np.float64)


def _world_to_local(
    points: np.ndarray, trans: np.ndarray, quat: np.ndarray
) -> np.ndarray:
    return np.asarray(
        gu.inv_transform_by_trans_quat(points, trans, quat), dtype=np.float64
    )


def _pad_center_world(trans: np.ndarray, quat: np.ndarray) -> np.ndarray:
    return _local_to_world(
        np.asarray(PAD_CENTER_LOCAL, dtype=np.float64).reshape(1, 3),
        trans,
        quat,
    )[0]


def _finger_pad_pose(franka, finger_link) -> tuple[np.ndarray, np.ndarray]:
    trans, quat = _finger_pose(franka, finger_link)
    return _pad_center_world(trans, quat), quat


def _sync_visual_pad(vis_pad, franka, finger_link) -> None:
    center, quat = _finger_pad_pose(franka, finger_link)
    vis_pad.set_pos(center, zero_velocity=True)
    vis_pad.set_quat(quat, zero_velocity=True)


def _contact_face_mask(rest_local: np.ndarray) -> np.ndarray:
    y_min = rest_local[:, 1].min()
    y_max = rest_local[:, 1].max()
    y_eps = 0.05 * (y_max - y_min + 1e-12)
    return rest_local[:, 1] <= y_min + y_eps


def _mount_pad_shell(
    gel_pad, mount_rest_local: np.ndarray, franka, finger_link
) -> tuple[int, int]:
    """Pin all verts except outward contact face (same idea as ball-demo bottom fix)."""
    contact = _contact_face_mask(mount_rest_local)
    shell_idx = np.where(~contact)[0].astype(np.int32)
    trans, quat = _finger_pose(franka, finger_link)
    targets = _local_to_world(mount_rest_local[shell_idx], trans, quat)
    gel_pad.set_vertex_constraints(
        verts_idx_local=shell_idx,
        target_poss=targets,
    )
    return len(shell_idx), int(contact.sum())


def _mount_back_face_verts(gel_pad, rest_local: np.ndarray, franka, finger_link) -> int:
    """Deprecated alias: use _mount_pad_shell."""
    n_shell, _ = _mount_pad_shell(gel_pad, rest_local, franka, finger_link)
    return n_shell


def _pad_positions_local(
    gel_pad, franka, finger_link, rest_local: np.ndarray
) -> np.ndarray:
    """FEM verts in finger-local frame (so speckle ignores rigid finger motion)."""
    pos_world = _fem_positions(gel_pad)
    trans, quat = _finger_pose(franka, finger_link)
    return _world_to_local(pos_world, trans, quat)


def _settle_pad_on_finger(
    scene,
    gel_pad,
    franka,
    finger_link,
    motors_dof: np.ndarray,
    fingers_dof: np.ndarray,
    arm_q,
    finger_open: float,
    mount_rest_local: np.ndarray,
    settle_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Optionally relax pad on finger; default 0 steps avoids FEM self-contact overflow."""
    for _ in range(settle_steps):
        franka.control_dofs_position(arm_q[motors_dof], motors_dof)
        franka.control_dofs_position(finger_open, fingers_dof)
        _mount_pad_shell(gel_pad, mount_rest_local, franka, finger_link)
        scene.step()
    trans, quat = _finger_pose(franka, finger_link)
    if settle_steps == 0:
        rest_local = np.asarray(mount_rest_local, dtype=np.float64)
        rest_world = _local_to_world(rest_local, trans, quat)
    else:
        rest_world = _fem_positions(gel_pad)
        rest_local = _world_to_local(rest_world, trans, quat)
    return rest_world, rest_local


def _fem_positions(entity) -> np.ndarray:
    pos = tensor_to_array(entity.get_state().pos, dtype=np.float64)
    return pos[0] if pos.ndim == 3 else pos


def _make_speckle_texture(size: int = 512, n_dots: int = 12000) -> np.ndarray:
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


def _barycentric_2d(p: np.ndarray, tri_uv: np.ndarray) -> np.ndarray | None:
    v0, v1, v2 = tri_uv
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


def _find_xz_corners(
    rest_pos: np.ndarray, idx: np.ndarray
) -> tuple[int, int, int, int]:
    xz = rest_pos[idx][:, (0, 2)]
    xmin, xmax = xz[:, 0].min(), xz[:, 0].max()
    zmin, zmax = xz[:, 1].min(), xz[:, 1].max()
    corners = []
    for cx, cz in ((xmin, zmin), (xmax, zmin), (xmin, zmax), (xmax, zmax)):
        d = (xz[:, 0] - cx) ** 2 + (xz[:, 1] - cz) ** 2
        corners.append(int(idx[int(np.argmin(d))]))
    return tuple(corners)


def _build_pad_contact_face(
    rest_pos: np.ndarray, tris: np.ndarray
) -> PadContactSurface:
    y_min, y_max = rest_pos[:, 1].min(), rest_pos[:, 1].max()
    thickness = y_max - y_min + 1e-12
    for frac in (0.05, 0.25, 0.5):
        y_eps = frac * thickness
        contact_tris = tris[np.all(rest_pos[tris, 1] <= y_min + y_eps, axis=1)]
        if len(contact_tris) > 0:
            break
    if len(contact_tris) == 0:
        gs.raise_exception("No pad contact (-Y) triangles.")
    xmin, xmax = rest_pos[:, 0].min(), rest_pos[:, 0].max()
    zmin, zmax = rest_pos[:, 2].min(), rest_pos[:, 2].max()
    vert_uv = np.zeros((len(rest_pos), 2))
    vert_uv[:, 0] = (rest_pos[:, 0] - xmin) / (xmax - xmin + 1e-12)
    vert_uv[:, 1] = (rest_pos[:, 2] - zmin) / (zmax - zmin + 1e-12)
    contact_vert_idx = np.unique(contact_tris.ravel())
    corner_idx = _find_xz_corners(rest_pos, contact_vert_idx)
    return PadContactSurface(
        contact_tris=contact_tris,
        vert_uv=vert_uv,
        xz_bounds=(xmin, xmax, zmin, zmax),
        contact_vert_idx=contact_vert_idx,
        corner_idx=corner_idx,
    )


def _corner_pinned_disp_xz(
    pos: np.ndarray, rest_pos: np.ndarray, surf: PadContactSurface
) -> tuple[np.ndarray, np.ndarray]:
    idx = surf.contact_vert_idx
    disp_x = pos[idx, 0] - rest_pos[idx, 0]
    disp_z = pos[idx, 2] - rest_pos[idx, 2]
    uv = surf.vert_uv[idx]
    cidx = surf.corner_idx
    d_corners = np.zeros((4, 2))
    idx_map = {int(vi): i for i, vi in enumerate(idx)}
    for i, ci in enumerate(cidx):
        d_corners[i] = (disp_x[idx_map[ci]], disp_z[idx_map[ci]])
    rel_x = disp_x.copy()
    rel_z = disp_z.copy()
    for i, vi in enumerate(idx):
        u, v = uv[i]
        d_rigid_x = (
            (1.0 - u) * (1.0 - v) * d_corners[0, 0]
            + u * (1.0 - v) * d_corners[1, 0]
            + (1.0 - u) * v * d_corners[2, 0]
            + u * v * d_corners[3, 0]
        )
        d_rigid_z = (
            (1.0 - u) * (1.0 - v) * d_corners[0, 1]
            + u * (1.0 - v) * d_corners[1, 1]
            + (1.0 - u) * v * d_corners[2, 1]
            + u * v * d_corners[3, 1]
        )
        rel_x[i] -= d_rigid_x
        rel_z[i] -= d_rigid_z
    return rel_x, rel_z


def _rasterize_speckle_rest(surf: PadContactSurface, texture: np.ndarray) -> np.ndarray:
    img = np.full((PANEL_RES, PANEL_RES, 3), 218, dtype=np.uint8)
    for tri in surf.contact_tris:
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


def _build_warper(surf: PadContactSurface, rest_img: np.ndarray) -> SpeckleWarper:
    xmin, xmax, zmin, zmax = surf.xz_bounds
    yy, xx = np.mgrid[0:PANEL_RES, 0:PANEL_RES]
    panel_u = xx / (PANEL_RES - 1)
    panel_v = 1.0 - yy / (PANEL_RES - 1)
    vert_uv = surf.vert_uv[surf.contact_vert_idx]
    zero = np.zeros(len(surf.contact_vert_idx))
    return SpeckleWarper(
        rest_img=rest_img,
        panel_u=panel_u,
        panel_v=panel_v,
        vert_uv_contact=vert_uv,
        width=xmax - xmin,
        height=zmax - zmin,
        interp_du=LinearNDInterpolator(vert_uv, zero, fill_value=0.0),
        interp_dv=LinearNDInterpolator(vert_uv, zero, fill_value=0.0),
    )


def _update_warper(
    warper: SpeckleWarper,
    pos: np.ndarray,
    rest_pos: np.ndarray,
    surf: PadContactSurface,
) -> None:
    du, dv = _corner_pinned_disp_xz(pos, rest_pos, surf)
    warper.interp_du = LinearNDInterpolator(warper.vert_uv_contact, du, fill_value=0.0)
    warper.interp_dv = LinearNDInterpolator(warper.vert_uv_contact, dv, fill_value=0.0)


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


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _add_floor(scene) -> None:
    scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, -0.05), size=(2.0, 2.0, 0.1), fixed=True),
        material=gs.materials.Rigid(),
    )


def _finger_pose_at_grasp_ready() -> tuple[np.ndarray, np.ndarray]:
    """One mini build to place the gel pad where left_finger is at demo pre-grasp pose."""
    probe = gs.Scene(sim_options=gs.options.SimOptions(dt=1.0 / 60))
    _add_floor(probe)
    franka = probe.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    probe.build(n_envs=0)
    grasp_quat = gu.xyz_to_quat(
        np.array([0.0, 180.0, 0.0], dtype=np.float64), degrees=True
    )
    ee = franka.get_link(EE_LINK)
    motors = np.arange(franka.n_dofs - 2)
    pre_pos = np.array(
        [SPHERE_INIT_XY[0], SPHERE_INIT_XY[1], ROBOT_INIT_HEIGHT], dtype=np.float64
    )
    q = franka.inverse_kinematics(
        link=ee, pos=pre_pos, quat=grasp_quat, dofs_idx_local=motors
    )
    franka.set_qpos(q)
    probe.step()
    finger = franka.get_link(LEFT_FINGER)
    return _finger_pose(franka, finger)


def _grasp_targets(step: int, sim_hz: int) -> tuple[np.ndarray, float, str]:
    """Return (ee_pos, finger_cmd, gripper_mode) with gripper_mode in ('pos', 'force')."""
    sx, sy = SPHERE_INIT_XY
    hover = np.array([sx, sy, ROBOT_INIT_HEIGHT], dtype=np.float64)
    pinch = np.array([sx, sy, SPHERE_RADIUS + 0.085], dtype=np.float64)
    lift = np.array([sx, sy, ROBOT_INIT_HEIGHT + 0.08], dtype=np.float64)
    t = step / sim_hz

    if t < 1.0:
        return hover, 0.04, "pos"
    if t < 2.8:
        u = _smoothstep((t - 1.0) / 1.8)
        return hover * (1.0 - u) + pinch * u, 0.04, "pos"
    if t < 4.5:
        return pinch, -0.03, "force"
    if t < 6.5:
        u = _smoothstep((t - 4.5) / 2.0)
        return pinch * (1.0 - u) + lift * u, -0.03, "force"
    return lift, -0.03, "force"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    gs.init(
        backend=gs.gpu if args.gpu else gs.cpu,
        precision="64",
        logging_level="info",
    )

    grasp_quat = gu.xyz_to_quat(
        np.array([0.0, 180.0, 0.0], dtype=np.float64), degrees=True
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
                enable_rigid_fem_contact=FRANKA_ENABLE_RIGID_FEM_CONTACT,
                fem_floor_contact_type="none",
                pcg_threshold=1e-8,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.5, 0.0, 0.7),
                camera_lookat=(0.2, 0.0, 0.1),
                refresh_rate=60,
            ),
            show_viewer=args.vis,
        )

        _add_floor(scene)
        franka = scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml")
        )
        sphere = scene.add_entity(
            morph=gs.morphs.Sphere(
                radius=SPHERE_RADIUS,
                pos=(*SPHERE_INIT_XY, SPHERE_RADIUS),
            ),
            material=gs.materials.Rigid(rho=300.0, friction=0.6, coup_friction=0.6),
            surface=gs.surfaces.Default(color=(1.0, 0.5, 0.5, 1.0)),
        )

        finger_link = franka.get_link(LEFT_FINGER)
        print("Probing left_finger pose at pre-grasp (one-time mini build)...")
        f_trans, f_quat = _finger_pose_at_grasp_ready()
        pad_center_world = _pad_center_world(f_trans, f_quat)

        gel_pad = scene.add_entity(
            morph=gs.morphs.Box(
                size=PAD_SIZE_LOCAL,
                pos=tuple(pad_center_world.tolist()),
                quat=tuple(float(x) for x in f_quat),
                nobisect=False,
                maxvolume=PAD_MAXVOLUME,
            ),
            material=gs.materials.FEM.Elastic(
                E=PAD_FEM_E,
                nu=0.45,
                rho=1000.0,
                model="linear_corotated",
                friction_mu=0.6,
            ),
            surface=gs.surfaces.Default(color=(0.35, 0.35, 0.35, 1.0)),
        )
        vis_pad = scene.add_entity(
            morph=gs.morphs.Box(
                size=PAD_SIZE_LOCAL,
                pos=tuple(pad_center_world.tolist()),
                quat=tuple(float(x) for x in f_quat),
                fixed=True,
            ),
            material=gs.materials.Rigid(),
            surface=tex_surface,
        )

        cam = scene.add_camera(
            res=(PANEL_RES, PANEL_RES),
            pos=CAM_POS,
            lookat=CAM_LOOKAT,
            fov=40,
            GUI=False,
        )

        scene.build(n_envs=0)

        motors_dof = np.arange(franka.n_dofs - 2)
        fingers_dof = np.arange(franka.n_dofs - 2, franka.n_dofs)
        ee_link = franka.get_link(EE_LINK)

        all_dof = np.arange(franka.n_dofs)
        franka.set_dofs_kp(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
            dofs_idx_local=all_dof,
        )
        franka.set_dofs_kv(
            [450, 450, 350, 350, 200, 200, 200, 10, 10],
            dofs_idx_local=all_dof,
        )

        q0 = franka.inverse_kinematics(
            link=ee_link,
            pos=np.array([SPHERE_INIT_XY[0], SPHERE_INIT_XY[1], ROBOT_INIT_HEIGHT]),
            quat=grasp_quat,
            dofs_idx_local=motors_dof,
        )
        franka.set_qpos(q0)
        franka.control_dofs_position(q0[motors_dof], motors_dof)
        franka.control_dofs_position(0.04, fingers_dof)

        trans0, quat0 = _finger_pose(franka, finger_link)
        rest_world = tensor_to_array(gel_pad.init_positions, dtype=np.float64)
        mount_rest_local = _world_to_local(rest_world, trans0, quat0)
        tris = np.asarray(gel_pad.surface_triangles, dtype=np.int64)
        pad_contact = _build_pad_contact_face(mount_rest_local, tris)
        n_shell, n_contact_free = _mount_pad_shell(
            gel_pad, mount_rest_local, franka, finger_link
        )
        print(
            f"Settling pad on finger (shell pinned={n_shell}, contact free={n_contact_free})..."
        )
        rest_world, rest_local = _settle_pad_on_finger(
            scene,
            gel_pad,
            franka,
            finger_link,
            motors_dof,
            fingers_dof,
            q0,
            0.04,
            mount_rest_local,
        )
        _sync_visual_pad(vis_pad, franka, finger_link)

        print(
            f"pad local size_mm=({PAD_SIZE_LOCAL[0] * 1e3:.1f}, {PAD_SIZE_LOCAL[1] * 1e3:.1f}, "
            f"{PAD_SIZE_LOCAL[2] * 1e3:.1f})  center_local={PAD_CENTER_LOCAL}  "
            f"shell_pinned={n_shell}  contact_free={n_contact_free}  "
            f"fem_verts={gel_pad.n_vertices}  pad_maxvolume={PAD_MAXVOLUME:.2e}"
        )

        print("Building rest speckle panel (finger-local frame)...")
        rest_img = _rasterize_speckle_rest(pad_contact, speckle)
        warper = _build_warper(pad_contact, rest_img)

        sim_hz = 60
        horizon = int(args.seconds * sim_hz)
        frame_stride = max(1, int(round(sim_hz / VIDEO_FPS)))
        if "PYTEST_VERSION" in os.environ:
            horizon = 40
            frame_stride = 8

        frames: list[np.ndarray] = []
        _sync_visual_pad(vis_pad, franka, finger_link)
        rgb0, _, _, _ = cam.render(rgb=True, force_render=True)
        frames.append(
            _compose_frame(rgb0, warper.warp(rest_local, rest_local, pad_contact))
        )

        print(f"\nAuto grasp {args.seconds:.0f}s, side-by-side @ {VIDEO_FPS:.0f} fps\n")

        for step in range(horizon):
            ee_pos, finger_cmd, grip_mode = _grasp_targets(step, sim_hz)
            q_arm = franka.inverse_kinematics(
                link=ee_link,
                pos=ee_pos,
                quat=grasp_quat,
                dofs_idx_local=motors_dof,
            )
            franka.control_dofs_position(q_arm[motors_dof], motors_dof)
            if grip_mode == "force":
                franka.control_dofs_force(
                    np.array([-3.0, -3.0], dtype=np.float64), fingers_dof
                )
            else:
                franka.control_dofs_force(np.zeros(2, dtype=np.float64), fingers_dof)
                franka.control_dofs_position(finger_cmd, fingers_dof)
            _mount_pad_shell(gel_pad, mount_rest_local, franka, finger_link)
            scene.step()

            if (step + 1) % frame_stride != 0:
                continue
            _sync_visual_pad(vis_pad, franka, finger_link)
            pos_local = _pad_positions_local(gel_pad, franka, finger_link, rest_local)
            _update_warper(warper, pos_local, rest_local, pad_contact)
            speckle_img = warper.warp(pos_local, rest_local, pad_contact)
            rgb, _, _, _ = cam.render(rgb=True, force_render=True)
            frames.append(_compose_frame(rgb, speckle_img))
            if step % (sim_hz * 2) == 0:
                d_y = np.linalg.norm(
                    (pos_local - rest_local)[pad_contact.contact_vert_idx, 1]
                )
                print(
                    f"t={step / sim_hz:.1f}s  contact_y_disp_max={d_y * 1e3:.3f}mm  "
                    f"frames={len(frames)}"
                )

    _write_mp4(OUT_MP4, frames, VIDEO_FPS)
    print("Done.")


if __name__ == "__main__":
    main()
