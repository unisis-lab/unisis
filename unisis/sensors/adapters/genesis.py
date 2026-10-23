"""Genesis RGB camera and tactile sensor create/read adapters."""

from __future__ import annotations

from typing import Any, Dict, Optional

from unisis.sensors.camera import RGBCameraConfig, coerce_rgb_camera_config
from unisis.sensors.tactile_config import coerce_tactile_sensor_config

_GENESIS_OFFSCREEN_VIEWPORT_PATCHED = False


def ensure_genesis_offscreen_camera_res_patch() -> None:
    """Fix Genesis viewer offscreen render using window size instead of camera.res.

    Upstream ``Viewer._event_loop_step_offscreen`` overwrites each camera FBO
    viewport with ``_offscreen_viewport_size`` (interactive viewer resolution).
    With ``show_viewer=True`` that yields HxW like 2338×3117 while
    RasterizerCamera caches expect e.g. 480×640 and crash on assignment.
    Temporarily force ``_offscreen_viewport_size`` to the camera target size.
    """
    global _GENESIS_OFFSCREEN_VIEWPORT_PATCHED
    if _GENESIS_OFFSCREEN_VIEWPORT_PATCHED:
        return
    try:
        from genesis.ext.pyrender.viewer import Viewer
    except Exception:
        return

    if getattr(Viewer, "_unisis_keep_camera_viewport", False):
        _GENESIS_OFFSCREEN_VIEWPORT_PATCHED = True
        return

    _orig = Viewer._event_loop_step_offscreen

    def _event_loop_step_offscreen_keep_camera_res(self):
        pending = self._offscreen_pending_render
        saved = None
        if pending is not None:
            _camera, target, _normal, _skip = pending
            tw = int(getattr(target, "viewport_width", 0) or 0)
            th = int(getattr(target, "viewport_height", 0) or 0)
            if tw > 0 and th > 0:
                saved = self._offscreen_viewport_size
                self._offscreen_viewport_size = (tw, th)
        try:
            return _orig(self)
        finally:
            if saved is not None:
                self._offscreen_viewport_size = saved

    Viewer._event_loop_step_offscreen = _event_loop_step_offscreen_keep_camera_res
    Viewer._unisis_keep_camera_viewport = True
    _GENESIS_OFFSCREEN_VIEWPORT_PATCHED = True


def apply_rasterizer_shadow_config(backend_obj: Any, config: Dict[str, Any]) -> None:
    """Apply optional ``shadow`` flag onto Genesis rasterizer context."""
    if "shadow" not in config:
        return
    context = None
    shared_metadata = getattr(backend_obj, "_shared_metadata", None)
    if shared_metadata is not None:
        context = getattr(shared_metadata, "context", None)
    if context is None:
        visualizer = getattr(backend_obj, "_visualizer", None)
        context = getattr(visualizer, "context", None)
    if context is not None and hasattr(context, "shadow"):
        context.shadow = bool(config["shadow"])


def _to_numpy(arr: Any) -> Any:
    if arr is None:
        return None
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return arr


def _expected_res_hw(config: Dict[str, Any]) -> tuple[int, int] | None:
    """Return (height, width) from camera config ``res`` (stored as W,H)."""
    res_raw = None
    if hasattr(config, "res"):
        res_raw = config.res
    elif isinstance(config, dict):
        res_raw = config.get("res")
    if not isinstance(res_raw, (list, tuple)) or len(res_raw) < 2:
        return None
    w, h = int(res_raw[0]), int(res_raw[1])
    if w <= 0 or h <= 0:
        return None
    return h, w


def _resize_rgb_hw(rgb: Any, height: int, width: int) -> Any:
    """Resize HxWx3 RGB to ``(height, width)`` (area downsample / bilinear up)."""
    import numpy as np

    image = _to_numpy(rgb)
    if image is None:
        return None
    image = np.asarray(image)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        return image
    if int(image.shape[0]) == int(height) and int(image.shape[1]) == int(width):
        return image
    try:
        import cv2

        out = cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    except Exception:
        try:
            from PIL import Image

            out = np.asarray(
                Image.fromarray(image.astype(np.uint8)).resize(
                    (int(width), int(height)), Image.BILINEAR
                )
            )
        except Exception:
            return image
    return out


def create_entity_camera(
    scene: Any,
    entity: Any,
    config: Dict[str, Any],
    *,
    entity_idx: Optional[int] = None,
    link_idx_local: Optional[int] = None,
    gs: Any = None,
) -> Any:
    """Create a Genesis ``RasterizerCamera`` attached to an entity link."""
    ensure_genesis_offscreen_camera_res_patch()
    if gs is None:
        raise ValueError("Genesis module ``gs`` is required for create_entity_camera")
    if entity_idx is None:
        be = getattr(entity, "backend_entity", None) or getattr(
            entity, "_backend_entity", None
        )
        if be is None:
            raise ValueError(
                "Entity has no backend_entity; add_entity_sensor must be called after create_scene"
            )
        entity_idx = getattr(be, "idx", None)
    if entity_idx is None:
        raise ValueError("Backend entity has no idx")
    if link_idx_local is None:
        raise ValueError("link_idx_local is required for Genesis entity camera")

    cam = coerce_rgb_camera_config(config)
    # Genesis RasterizerCameraOptions.fov is degrees (same as Unisis canonical).
    opts = gs.sensors.RasterizerCameraOptions(
        res=cam.res,
        pos=cam.pos,
        lookat=cam.lookat,
        up=cam.up,
        fov=float(cam.fov_deg),
        near=float(cam.near_m),
        far=float(cam.far_m),
        entity_idx=int(entity_idx),
        link_idx_local=int(link_idx_local),
    )
    return scene.add_sensor(opts)


def read_entity_camera(backend_sensor: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    """Read current RGB/depth from a Genesis entity RasterizerCamera."""
    ensure_genesis_offscreen_camera_res_patch()
    apply_rasterizer_shadow_config(backend_sensor, config)
    data = backend_sensor.read()
    rgb = _to_numpy(data.rgb if hasattr(data, "rgb") else None)
    hw = _expected_res_hw(config)
    if hw is not None and rgb is not None:
        rgb = _resize_rgb_hw(rgb, hw[0], hw[1])
    out: Dict[str, Any] = {"rgb": rgb, "depth": None}
    depth = getattr(data, "depth", None)
    if depth is not None:
        out["depth"] = _to_numpy(depth)
    return out


def create_scene_camera(scene: Any, config: Dict[str, Any]) -> Any:
    """Add a Genesis scene-level camera (must be before ``scene.build()``)."""
    ensure_genesis_offscreen_camera_res_patch()
    # Scene cameras use world-frame defaults (different from wrist/entity defaults).
    if isinstance(config, RGBCameraConfig):
        pos, lookat, up = config.pos, config.lookat, config.up
        res, fov, near, far = config.res, config.fov_deg, config.near_m, config.far_m
        gui, debug = False, False
    else:
        d = dict(config or {})
        pos = tuple(d.get("pos", (0.0, -2.0, 1.0)))[:3]
        lookat = tuple(d.get("lookat", (0.0, 0.0, 0.5)))[:3]
        up = tuple(d.get("up", (0.0, 0.0, 1.0)))[:3]
        res_raw = d.get("res", (320, 240))
        if isinstance(res_raw, (list, tuple)) and len(res_raw) >= 2:
            res = (int(res_raw[0]), int(res_raw[1]))
        else:
            res = (320, 240)
        fov = float(d.get("fov_deg", d.get("fov", 60.0)))
        near = float(d.get("near_m", d.get("near", 0.05)))
        far = float(d.get("far_m", d.get("far", 100.0)))
        gui = bool(d.get("GUI", False))
        debug = bool(d.get("debug", False))
    return scene.add_camera(
        pos=pos,
        lookat=lookat,
        up=up,
        res=res,
        fov=float(fov),
        near=float(near),
        far=float(far),
        GUI=gui,
        debug=debug,
    )


def read_scene_camera(backend_camera: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    """Get a frame from a Genesis scene camera via ``render()``."""
    ensure_genesis_offscreen_camera_res_patch()
    want_depth = "depth" in (config.get("output") or ("rgb",))
    apply_rasterizer_shadow_config(backend_camera, config)
    result = backend_camera.render(rgb=True, depth=want_depth)
    if isinstance(result, (tuple, list)):
        rgb = result[0] if len(result) > 0 else None
        depth = result[1] if want_depth and len(result) > 1 else None
    else:
        rgb = result
        depth = None
    rgb = _to_numpy(rgb)
    # With an on-screen Genesis viewer, some builds return the viewer framebuffer
    # size instead of camera.res — force the configured HxW for dataset/PiP use.
    hw = _expected_res_hw(config)
    if hw is None:
        cam_res = getattr(backend_camera, "res", None)
        if isinstance(cam_res, (list, tuple)) and len(cam_res) >= 2:
            hw = (int(cam_res[1]), int(cam_res[0]))  # res is (W,H)
    if hw is not None and rgb is not None:
        rgb = _resize_rgb_hw(rgb, hw[0], hw[1])
    return {"rgb": rgb, "depth": _to_numpy(depth)}


# --- Tactile (ContactDepthProbe / ElastomerDisplacement / ElastomerTaxel) ---


def _link_name(link: Any) -> str:
    return str(getattr(link, "name", "") or "")


def _link_has_trackable_point_cloud_mesh(link: Any) -> bool:
    """Whether Genesis ElastomerTaxel can sample a mesh point cloud from this link.

    Libero/MJCF assets often add a free-joint parent link with no geoms; auto-tracking
    those links makes ``sensor.build()`` fail with "No mesh geometry on tracked link".
    """
    n_geoms = int(getattr(link, "n_geoms", len(getattr(link, "geoms", ()))))
    n_vgeoms = int(getattr(link, "n_vgeoms", len(getattr(link, "vgeoms", ()))))
    return n_geoms > 0 or n_vgeoms > 0


def _select_preferred_track_links(links: list[Any]) -> list[Any]:
    """Prefer Libero/Hope ``object`` child links over other MJCF links."""
    object_links = [
        link
        for link in links
        if _link_name(link) == "object"
        and _link_has_trackable_point_cloud_mesh(link)
    ]
    if object_links:
        return object_links
    return [link for link in links if _link_has_trackable_point_cloud_mesh(link)]


def _entity_is_scene_fixed(ent: Any) -> bool:
    """True for YAML ``fixed: true`` props (table, walls, etc.), not manipulable objects."""
    morph = getattr(ent, "_morph", None)
    if morph is not None and bool(getattr(morph, "fixed", False)):
        return True
    return bool(getattr(ent, "is_fixed", False))


def _resolve_elastomer_track_link_idxs(
    scene: Any,
    entity_idx: int,
    config: Dict[str, Any],
) -> list[int]:
    """Global link indices for Genesis 0.4.7+ ElastomerTaxel SDF / point-cloud tracking."""
    explicit = config.get("track_link_idx")
    if explicit is not None:
        return [int(x) for x in explicit]

    track_entity_idxs = config.get("track_entity_idx")
    if track_entity_idxs is not None:
        wanted = {int(x) for x in track_entity_idxs}
        out: list[int] = []
        for ent in scene.entities:
            if ent.idx not in wanted:
                continue
            if _entity_is_scene_fixed(ent):
                continue
            for link in _select_preferred_track_links(list(ent.links)):
                out.append(int(link.idx))
        if out:
            return out

    out = []
    for ent in scene.entities:
        if ent.idx == entity_idx:
            continue
        if _entity_is_scene_fixed(ent):
            continue
        for link in _select_preferred_track_links(list(ent.links)):
            out.append(int(link.idx))
    if not out:
        raise RuntimeError(
            "ElastomerTaxel (genesis-world>=0.4.7) requires track_link_idx or other "
            "scene entities with mesh geometry to auto-track. Set track_link_idx / "
            "track_entity_idx in the tactile config."
        )
    return out


def _build_tactile_probe_layout(config: Dict[str, Any]) -> tuple[Any, Any]:
    """Return (probe_local_pos, probe_local_normal) for tactile sensors."""
    from unisis.sensors.tactile import grid_on_plane, hemisphere

    tac = coerce_tactile_sensor_config(config)
    layout = tac.layout
    if layout == "grid_on_plane":
        grid = grid_on_plane(tac.grid_lo, tac.grid_hi, tac.normal, tac.nx, tac.ny)
        return grid, tac.normal
    if layout == "hemisphere":
        probe_local_pos = hemisphere(tac.radius, tac.n_theta, tac.n_phi, lower=True)
        return probe_local_pos, tac.normal
    if layout == "points":
        import numpy as np

        probe_local_pos = tac.probe_local_pos
        if probe_local_pos is None:
            raise ValueError(
                "layout='points' requires config['probe_local_pos'] (N, 3)"
            )
        if hasattr(probe_local_pos, "cpu") and hasattr(probe_local_pos, "numpy"):
            probe_local_pos = probe_local_pos.cpu().numpy()
        else:
            probe_local_pos = np.asarray(probe_local_pos, dtype=np.float64)
        if probe_local_pos.ndim == 1 and len(probe_local_pos) == 3:
            probe_local_pos = probe_local_pos.reshape(1, 3)
        return probe_local_pos, tac.probe_local_normal
    raise ValueError(
        f"tactile layout must be 'grid_on_plane', 'hemisphere', or 'points'; got '{layout}'"
    )


def _resolve_tactile_impl(config: Dict[str, Any], gs: Any) -> str:
    """Pick Genesis tactile backend.

    ``contact`` (default on Genesis 1.0+): finger probes vs any rigid body in
    physics contact — no ``track_entity_id`` / mesh point cloud.
    ``elastomer``: legacy ElastomerDisplacement or ElastomerTaxel SDF tracking.
    """
    mode = str(config.get("mode", "auto")).lower()
    contact_opts = getattr(gs.sensors, "ContactDepthProbe", None)
    elastomer_disp = getattr(gs.sensors, "ElastomerDisplacement", None)
    elastomer_taxel = getattr(gs.sensors, "ElastomerTaxel", None)

    if mode in ("contact", "contact_depth"):
        if contact_opts is None:
            raise RuntimeError(
                "tactile mode='contact' requires gs.sensors.ContactDepthProbe."
            )
        return "contact_depth"
    if mode == "elastomer":
        if elastomer_disp is not None:
            return "elastomer_displacement"
        if elastomer_taxel is not None:
            return "elastomer_taxel"
        raise RuntimeError(
            "tactile mode='elastomer' requires ElastomerDisplacement or ElastomerTaxel."
        )
    if mode not in ("auto", ""):
        raise ValueError(
            f"tactile mode must be 'auto', 'contact', or 'elastomer'; got {mode!r}"
        )
    if contact_opts is not None:
        return "contact_depth"
    if elastomer_disp is not None:
        return "elastomer_displacement"
    if elastomer_taxel is not None:
        return "elastomer_taxel"
    raise RuntimeError(
        "No tactile sensor backend in this Genesis build "
        "(ContactDepthProbe / ElastomerDisplacement / ElastomerTaxel)."
    )


def _flatten_probe_positions(probe_local_pos: Any) -> Any:
    """Genesis ContactDepthProbe expects (N, 3); grid layouts are (ny, nx, 3)."""
    import numpy as np

    pos = np.asarray(probe_local_pos, dtype=np.float64)
    if pos.ndim == 3:
        return pos.reshape(-1, 3)
    if pos.ndim == 2 and pos.shape[-1] == 3:
        return pos
    if pos.ndim == 1 and pos.size == 3:
        return pos.reshape(1, 3)
    return pos.reshape(-1, 3)


def _tactile_depth_to_displacement(depth: Any, probe_local_normal: Any) -> Any:
    """Map per-probe contact depth (m) to link-frame displacement (N, 3)."""
    import numpy as np

    depth_arr = np.asarray(depth, dtype=np.float64)
    if depth_arr.ndim == 2:
        depth_arr = depth_arr.reshape(-1)
    elif depth_arr.ndim > 2:
        depth_arr = depth_arr.reshape(-1)
    n_probes = int(depth_arr.shape[0])

    normal = np.asarray(probe_local_normal, dtype=np.float64)
    if normal.ndim == 1 and len(normal) == 3:
        normals = np.broadcast_to(normal.reshape(1, 3), (n_probes, 3)).copy()
    else:
        normals = np.asarray(normal, dtype=np.float64).reshape(n_probes, 3)
    return depth_arr.reshape(n_probes, 1) * normals


def create_entity_tactile(
    scene: Any,
    entity: Any,
    config: Dict[str, Any],
    *,
    entity_idx: Optional[int] = None,
    link_idx_local: Optional[int] = None,
    gs: Any = None,
) -> Any:
    """Add a tactile sensor on a robot link (contact-depth or elastomer)."""
    del entity  # entity_idx / link_idx_local resolved by the engine
    if gs is None:
        raise ValueError("Genesis module ``gs`` is required for create_entity_tactile")
    if entity_idx is None:
        raise ValueError("entity_idx is required for Genesis entity tactile")
    if link_idx_local is None:
        raise ValueError("link_idx_local is required for Genesis entity tactile")

    tac = coerce_tactile_sensor_config(config)
    probe_local_pos, probe_local_normal = _build_tactile_probe_layout(config)
    probe_radius = float(tac.probe_radius)
    dilate_coefficient = float(tac.dilate_coefficient)
    shear_coefficient = float(tac.shear_coefficient)
    twist_coefficient = float(tac.twist_coefficient)
    draw_debug = bool(tac.draw_debug)

    impl = _resolve_tactile_impl(config, gs)
    config["_tactile_impl"] = impl
    config["_probe_local_normal"] = probe_local_normal

    if impl == "contact_depth":
        ContactDepthProbeOpts = gs.sensors.ContactDepthProbe
        return scene.add_sensor(
            ContactDepthProbeOpts(
                entity_idx=int(entity_idx),
                link_idx_local=int(link_idx_local),
                probe_local_pos=_flatten_probe_positions(probe_local_pos),
                probe_radius=probe_radius,
                draw_debug=draw_debug,
            )
        )

    if impl == "elastomer_displacement":
        opts = gs.sensors.ElastomerDisplacement(
            entity_idx=int(entity_idx),
            link_idx_local=int(link_idx_local),
            probe_local_pos=probe_local_pos,
            probe_local_normal=probe_local_normal,
            probe_radius=probe_radius,
            dilate_coefficient=dilate_coefficient,
            shear_coefficient=shear_coefficient,
            twist_coefficient=twist_coefficient,
            draw_debug=draw_debug,
        )
        return scene.add_sensor(opts)

    track_link_idx = _resolve_elastomer_track_link_idxs(
        scene, int(entity_idx), config
    )
    n_track = max(1, len(track_link_idx))
    default_samples = max(500, 250 * n_track)
    n_sample = (
        int(tac.n_sample_points)
        if tac.n_sample_points is not None
        else default_samples
    )
    dilate_scale = (
        float(tac.dilate_scale)
        if tac.dilate_scale is not None
        else dilate_coefficient
    )
    shear_scale = (
        float(tac.shear_scale)
        if tac.shear_scale is not None
        else shear_coefficient
    )
    taxel_kwargs: Dict[str, Any] = dict(
        entity_idx=int(entity_idx),
        link_idx_local=int(link_idx_local),
        probe_local_pos=probe_local_pos,
        probe_local_normal=probe_local_normal,
        track_link_idx=track_link_idx,
        n_sample_points=n_sample,
        dilate_scale=dilate_scale,
        shear_scale=shear_scale,
    )
    if tac.lambda_d is not None:
        taxel_kwargs["lambda_d"] = float(tac.lambda_d)
    elif "dilate_coefficient" in config:
        taxel_kwargs["lambda_d"] = float(config["dilate_coefficient"])
    if tac.lambda_s is not None:
        taxel_kwargs["lambda_s"] = float(tac.lambda_s)
    return scene.add_sensor(gs.sensors.ElastomerTaxel(**taxel_kwargs))


def read_entity_tactile(backend_sensor: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    """Read tactile displacement (N, 3) and n_probes from a Genesis tactile sensor."""
    import numpy as np

    impl = config.get("_tactile_impl", "")
    data = backend_sensor.read()
    if impl == "contact_depth":
        depth = data if hasattr(data, "shape") else data
        depth = _to_numpy(depth)
        disp = _tactile_depth_to_displacement(
            depth, config.get("_probe_local_normal", (0.0, 0.0, -1.0))
        )
    else:
        disp = data if hasattr(data, "shape") else getattr(data, "displacement", data)
        disp = _to_numpy(disp)
        disp = np.asarray(disp, dtype=np.float64)
        if disp.ndim == 3:
            disp = disp.reshape(-1, 3)
        elif disp.ndim == 2 and disp.shape[-1] != 3 and disp.size % 3 == 0:
            disp = disp.reshape(-1, 3)
    n_probes = int(disp.shape[0]) if disp.ndim >= 1 else 0
    return {"displacement": disp, "n_probes": n_probes}
