"""Entity-attached camera, tactile sensor, and headless scene camera mixin for GenesisEngine."""

from typing import Any, Dict


class _GenesisSensorMixin:
    """Genesis camera and tactile sensor creation and output readout."""

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        """Add camera or tactile sensor attached to entity link. entity is Unisis BaseEntity with backend_entity set."""
        gs = self._get_genesis_module()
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
        link_name = config.get("link", "")
        if not link_name:
            raise ValueError("config['link'] (link name) is required")
        link_info = entity.get_link(link_name) if hasattr(entity, "get_link") else None
        if link_info is None:
            raise ValueError(
                f"Link '{link_name}' not found on entity (use entity.get_links() for names)"
            )
        link_idx_local = (
            link_info.get("index_local")
            if isinstance(link_info, dict)
            else getattr(link_info, "idx_local", None)
        )
        if link_idx_local is None:
            raise ValueError(f"Link '{link_name}' has no index_local")

        be_links = getattr(be, "links", None)
        idx_local_int = int(link_idx_local)
        if be_links is None or not (0 <= idx_local_int < len(be_links)):
            raise ValueError(
                f"Link '{link_name}' index {link_idx_local} not found on backend entity"
            )
        backend_link = be_links[idx_local_int]

        if config.get("type") == "tactile":
            return self._add_tactile_sensor(
                scene,
                entity_idx,
                backend_link,
                config,
                gs,
            )

        # Camera sensor (default)
        pos = tuple(config.get("pos", (0.05, 0.0, 0.02)))[:3]
        lookat = tuple(config.get("lookat", (0.2, 0.0, 0.0)))[:3]
        up = tuple(config.get("up", (0.0, 0.0, 1.0)))[:3]
        res = config.get("res", (320, 240))
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            res = (int(res[0]), int(res[1]))
        else:
            res = (320, 240)
        fov = float(config.get("fov", 60.0))
        near = float(config.get("near", 0.05))
        far = float(config.get("far", 100.0))
        opts = gs.sensors.RasterizerCameraOptions(
            res=res,
            pos=pos,
            lookat=lookat,
            up=up,
            fov=fov,
            near=near,
            far=far,
        )
        return scene.add_sensor(backend_link, opts)

    @staticmethod
    def _apply_rasterizer_shadow_config(
        backend_obj: Any, config: Dict[str, Any]
    ) -> None:
        if "shadow" not in config:
            return
        context = None
        sensor_array = getattr(backend_obj, "_array", None)
        if sensor_array is not None:
            context = getattr(sensor_array, "context", None)
        if context is None:
            visualizer = getattr(backend_obj, "_visualizer", None)
            context = getattr(visualizer, "context", None)
        if context is not None and hasattr(context, "shadow"):
            context.shadow = bool(config["shadow"])

    @staticmethod
    def _link_name(link: Any) -> str:
        return str(getattr(link, "name", "") or "")

    @classmethod
    def _select_preferred_track_links(cls, links: list[Any]) -> list[Any]:
        """Prefer Libero/Hope ``object`` child links over other MJCF links."""
        object_links = [
            link
            for link in links
            if cls._link_name(link) == "object"
            and cls._link_has_trackable_point_cloud_mesh(link)
        ]
        if object_links:
            return object_links
        return [
            link for link in links if cls._link_has_trackable_point_cloud_mesh(link)
        ]

    @staticmethod
    def _entity_is_scene_fixed(ent: Any) -> bool:
        """True for YAML ``fixed: true`` props (table, walls, etc.), not manipulable objects."""
        morph = getattr(ent, "_morph", None)
        if morph is not None and bool(getattr(morph, "fixed", False)):
            return True
        return bool(getattr(ent, "is_fixed", False))

    @staticmethod
    def _link_has_trackable_point_cloud_mesh(link: Any) -> bool:
        """Whether Genesis ElastomerTaxel can sample a mesh point cloud from this link.

        Libero/MJCF assets often add a free-joint parent link with no geoms; auto-tracking
        those links makes ``sensor.build()`` fail with "No mesh geometry on tracked link".
        """
        n_geoms = int(getattr(link, "n_geoms", len(getattr(link, "geoms", ()))))
        n_vgeoms = int(getattr(link, "n_vgeoms", len(getattr(link, "vgeoms", ()))))
        if n_geoms > 0 or n_vgeoms > 0:
            return True
        return False

    def _resolve_elastomer_track_link_idxs(
        self,
        scene: Any,
        entity_idx: int,
        config: Dict[str, Any],
    ) -> list[int]:
        """Global link indices for ElastomerTaxel SDF / point-cloud tracking."""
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
                if self._entity_is_scene_fixed(ent):
                    continue
                for link in self._select_preferred_track_links(list(ent.links)):
                    out.append(int(link.idx))
            if out:
                return out

        out = []
        for ent in scene.entities:
            if ent.idx == entity_idx:
                continue
            if self._entity_is_scene_fixed(ent):
                continue
            for link in self._select_preferred_track_links(list(ent.links)):
                out.append(int(link.idx))
        if not out:
            raise RuntimeError(
                "ElastomerTaxel requires track_link_idx or other "
                "scene entities with mesh geometry to auto-track. Set track_link_idx / "
                "track_entity_idx in the tactile config."
            )
        return out

    @staticmethod
    def _build_tactile_probe_layout(
        config: Dict[str, Any],
    ) -> tuple[Any, Any]:
        """Return (probe_local_pos, probe_local_normal) for tactile sensors."""
        from unisis.sensors.tactile import grid_on_plane, hemisphere

        layout = config.get("layout", "grid_on_plane")
        if layout == "grid_on_plane":
            grid_lo = tuple(config.get("grid_lo", (-0.006, 0.0, 0.04)))[:3]
            grid_hi = tuple(config.get("grid_hi", (0.008, 0.0, 0.05)))[:3]
            normal = tuple(config.get("normal", (0.0, -1.0, 0.0)))[:3]
            nx = int(config.get("nx", 8))
            ny = int(config.get("ny", 8))
            grid = grid_on_plane(grid_lo, grid_hi, normal, nx, ny)
            return grid, normal
        if layout == "hemisphere":
            radius = float(config.get("radius", 0.1))
            n_theta = int(config.get("n_theta", 4))
            n_phi = int(config.get("n_phi", 12))
            probe_local_pos = hemisphere(radius, n_theta, n_phi, lower=True)
            probe_local_normal = tuple(config.get("normal", (0.0, 0.0, -1.0)))[:3]
            return probe_local_pos, probe_local_normal
        if layout == "points":
            import numpy as np

            probe_local_pos = config.get("probe_local_pos")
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
            probe_local_normal = tuple(
                config.get("probe_local_normal", (0.0, 0.0, 1.0))
            )[:3]
            return probe_local_pos, probe_local_normal
        raise ValueError(
            f"tactile layout must be 'grid_on_plane', 'hemisphere', or 'points'; got '{layout}'"
        )

    @staticmethod
    def _resolve_tactile_impl(config: Dict[str, Any], gs: Any) -> str:
        """Pick Genesis tactile backend.

        ``contact`` (default): finger probes vs any rigid body in
        physics contact — no ``track_entity_id`` / mesh point cloud.
        ``elastomer``: ElastomerTaxel SDF tracking.
        """
        mode = str(config.get("mode", "auto")).lower()
        contact_opts = getattr(gs.sensors, "ContactDepthProbe", None)
        elastomer_taxel = getattr(gs.sensors, "ElastomerTaxel", None)

        if mode in ("contact", "contact_depth"):
            if contact_opts is None:
                raise RuntimeError(
                    "tactile mode='contact' requires gs.sensors.ContactDepthProbe."
                )
            return "contact_depth"
        if mode == "elastomer":
            if elastomer_taxel is not None:
                return "elastomer_taxel"
            raise RuntimeError(
                "tactile mode='elastomer' requires gs.sensors.ElastomerTaxel."
            )
        if mode not in ("auto", ""):
            raise ValueError(
                f"tactile mode must be 'auto', 'contact', or 'elastomer'; got {mode!r}"
            )
        if contact_opts is not None:
            return "contact_depth"
        if elastomer_taxel is not None:
            return "elastomer_taxel"
        raise RuntimeError(
            "No tactile sensor backend in this Genesis build "
            "(ContactDepthProbe / ElastomerTaxel)."
        )

    @staticmethod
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

    @staticmethod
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

    @staticmethod
    def _format_elastomer_track_links(
        scene: Any, track_link_idx: list[int], gs: Any
    ) -> Any:
        """Convert global link indices to Genesis link selectors."""
        indices_mod = gs.indices
        entities = list(getattr(scene, "entities", None) or ())
        name_counts: Dict[str, int] = {}
        link_map: Dict[int, tuple[Any, Any]] = {}
        for ent in entities:
            ent_name = getattr(ent, "name", None)
            if isinstance(ent_name, str) and ent_name:
                name_counts[ent_name] = name_counts.get(ent_name, 0) + 1
            for link in getattr(ent, "links", None) or ():
                idx = getattr(link, "idx", None)
                if idx is not None:
                    link_map[int(idx)] = (ent, link)

        selectors = []
        all_named = True
        for global_idx in track_link_idx:
            match = link_map.get(int(global_idx))
            if match is None:
                all_named = False
                break
            ent, link = match
            ent_name = getattr(ent, "name", None)
            idx_local = getattr(link, "idx_local", None)
            if (
                not isinstance(ent_name, str)
                or not ent_name
                or any(ch in ent_name for ch in ("*", "?", "["))
                or name_counts.get(ent_name, 0) != 1
                or idx_local is None
            ):
                all_named = False
                break
            selectors.append(
                indices_mod.Entity.named(ent_name).select(
                    indices_mod.Link.at(int(idx_local)),
                    per_item=True,
                )
            )
        if all_named and selectors:
            return tuple(selectors)

        return tuple(
            gs.options.indices._SolverLink(idx=int(i)) for i in track_link_idx
        )

    def _add_tactile_sensor(
        self,
        scene: Any,
        entity_idx: int,
        backend_link: Any,
        config: Dict[str, Any],
        gs: Any,
    ) -> Any:
        """Add tactile sensor on a robot link (contact-depth or elastomer)."""
        probe_local_pos, probe_local_normal = self._build_tactile_probe_layout(config)
        probe_radius = float(config.get("probe_radius", 0.002))
        dilate_coefficient = float(config.get("dilate_coefficient", 1e1))
        shear_coefficient = float(config.get("shear_coefficient", 1e-2))
        draw_debug = bool(config.get("draw_debug", False))

        impl = self._resolve_tactile_impl(config, gs)
        config["_tactile_impl"] = impl
        config["_probe_local_normal"] = probe_local_normal

        if impl == "contact_depth":
            opts = gs.sensors.ContactDepthProbe(
                probe_local_pos=self._flatten_probe_positions(probe_local_pos),
                probe_radius=probe_radius,
                draw_debug=draw_debug,
            )
            return scene.add_sensor(backend_link, opts)

        track_link_idx = self._resolve_elastomer_track_link_idxs(
            scene, entity_idx, config
        )
        n_track = max(1, len(track_link_idx))
        default_samples = max(500, 250 * n_track)
        formatted_track_links = self._format_elastomer_track_links(
            scene, track_link_idx, gs
        )
        taxel_kwargs: Dict[str, Any] = dict(
            probe_local_pos=probe_local_pos,
            probe_local_normal=probe_local_normal,
            track_link_idx=formatted_track_links,
            n_sample_points=int(config.get("n_sample_points", default_samples)),
            dilate_scale=float(config.get("dilate_scale", dilate_coefficient)),
            shear_scale=float(config.get("shear_scale", shear_coefficient)),
        )
        if "lambda_d" in config:
            taxel_kwargs["lambda_d"] = float(config["lambda_d"])
        elif "dilate_coefficient" in config:
            taxel_kwargs["lambda_d"] = float(config["dilate_coefficient"])
        if "lambda_s" in config:
            taxel_kwargs["lambda_s"] = float(config["lambda_s"])
        opts = gs.sensors.ElastomerTaxel(**taxel_kwargs)
        return scene.add_sensor(backend_link, opts)

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return current frame: for camera rgb/depth; for tactile displacement (N,3) and n_probes."""
        if config.get("type") == "tactile":
            import numpy as np

            impl = config.get("_tactile_impl", "")
            data = backend_sensor.read()
            if impl == "contact_depth":
                depth = data if hasattr(data, "shape") else data
                if hasattr(depth, "cpu"):
                    depth = depth.cpu()
                if hasattr(depth, "numpy"):
                    depth = depth.numpy()
                disp = self._tactile_depth_to_displacement(
                    depth, config.get("_probe_local_normal", (0.0, 0.0, -1.0))
                )
            else:
                disp = (
                    data
                    if hasattr(data, "shape")
                    else getattr(data, "displacement", data)
                )
                if hasattr(disp, "cpu"):
                    disp = disp.cpu()
                if hasattr(disp, "numpy"):
                    disp = disp.numpy()
                disp = np.asarray(disp, dtype=np.float64)
                if disp.ndim == 3:
                    disp = disp.reshape(-1, 3)
                elif disp.ndim == 2 and disp.shape[-1] != 3 and disp.size % 3 == 0:
                    disp = disp.reshape(-1, 3)
            n_probes = int(disp.shape[0]) if disp.ndim >= 1 else 0
            return {"displacement": disp, "n_probes": n_probes}

        # Camera sensor
        self._apply_rasterizer_shadow_config(backend_sensor, config)
        data = backend_sensor.read()
        rgb = data.rgb if hasattr(data, "rgb") else None
        if rgb is not None:
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu()
            if hasattr(rgb, "numpy"):
                rgb = rgb.numpy()
        out = {"rgb": rgb, "depth": None}
        depth = getattr(data, "depth", None)
        if depth is not None:
            if hasattr(depth, "cpu"):
                depth = depth.cpu()
            if hasattr(depth, "numpy"):
                depth = depth.numpy()
            out["depth"] = depth
        return out

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        """Add scene-level camera (headless). Must be called before scene is built."""
        pos = tuple(config.get("pos", (0.0, -2.0, 1.0)))[:3]
        lookat = tuple(config.get("lookat", (0.0, 0.0, 0.5)))[:3]
        up = tuple(config.get("up", (0.0, 0.0, 1.0)))[:3]
        res = config.get("res", (320, 240))
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            res = (int(res[0]), int(res[1]))
        else:
            res = (320, 240)
        fov = float(config.get("fov", 60.0))
        near = float(config.get("near", 0.05))
        far = float(config.get("far", 100.0))
        gui = config.get("GUI", False)
        debug = config.get("debug", False)
        cam = scene.add_camera(
            pos=pos,
            lookat=lookat,
            up=up,
            res=res,
            fov=fov,
            near=near,
            far=far,
            GUI=gui,
            debug=debug,
        )
        return cam

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get frame from scene camera via render()."""
        want_depth = "depth" in (config.get("output") or ("rgb",))
        self._apply_rasterizer_shadow_config(backend_camera, config)
        result = backend_camera.render(rgb=True, depth=want_depth)
        if isinstance(result, (tuple, list)):
            rgb = result[0] if len(result) > 0 else None
            depth = result[1] if want_depth and len(result) > 1 else None
        else:
            rgb = result
            depth = None
        if rgb is not None:
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu()
            if hasattr(rgb, "numpy"):
                rgb = rgb.numpy()
        if depth is not None:
            if hasattr(depth, "cpu"):
                depth = depth.cpu()
            if hasattr(depth, "numpy"):
                depth = depth.numpy()
        return {"rgb": rgb, "depth": depth}
