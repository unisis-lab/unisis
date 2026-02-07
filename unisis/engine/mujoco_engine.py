"""
MuJoCo backend: one MjModel/MjData per scene, entities bound after build.
"""

import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device
from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector


def _ensure_mujoco() -> bool:
    """Try import mujoco; on failure run uv pip install mujoco and retry."""
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        pass
    print("[MuJoCo] Package not found, installing with uv...")
    try:
        subprocess.run(
            [sys.executable, "-m", "uv", "pip", "install", "mujoco"],
            check=True,
            capture_output=True,
            timeout=120,
        )
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ) as e:
        print(f"[MuJoCo] uv install failed: {e}")
        return False
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        return False


def _read_mjcf_with_includes(path: str, base_dir: Optional[str] = None) -> str:
    """Read MJCF and inline <include>; strip compiler/option/default."""
    base_dir = base_dir or os.path.dirname(os.path.abspath(path))
    with open(path, "r") as f:
        raw = f.read()
    for tag in ("compiler", "option", "default"):
        raw = re.sub(rf"<{tag}[^>]*/>", "", raw)
        raw = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", "", raw, flags=re.DOTALL)
    max_includes = 20
    while max_includes > 0 and "<include" in raw.lower():
        max_includes -= 1
        match = re.search(r'<\s*include\s+file="([^"]+)"\s*/>', raw, re.IGNORECASE)
        if not match:
            break
        inc_path = os.path.normpath(os.path.join(base_dir, match.group(1)))
        if not os.path.isfile(inc_path):
            raw = raw[: match.start()] + raw[match.end() :]
            continue
        inc_dir = os.path.dirname(inc_path)
        inc_content = _read_mjcf_with_includes(inc_path, inc_dir)
        raw = raw[: match.start()] + inc_content + raw[match.end() :]
    return raw


class _MuJoCoSceneWrapper:
    """Holds entity configs, builds one MjModel/MjData, step() runs mj_step."""

    def __init__(self, show_viewer: bool = False):
        self.entity_configs: List[Dict[str, Any]] = []
        self.entity_refs: List[Any] = []  # MuJoCoEntity placeholders
        self.model = None
        self.data = None
        self._built = False
        self._show_viewer = show_viewer
        self._viewer = None
        self._step_count = 0

    def add_entity_config(self, config: dict, backend_entity: Any) -> None:
        self.entity_configs.append(config)
        self.entity_refs.append(backend_entity)

    def _build_single_mjcf_direct(self, path: str) -> None:
        """Read a single MJCF (e.g. Franka) directly, inject floor only, no multi-entity merge. Do not inline includes to avoid nested mujoco and XML_ERROR_MISMATCHED_ELEMENT."""
        import mujoco

        mjcf_dir = os.path.dirname(os.path.abspath(path))
        with open(path, "r") as f:
            raw = f.read()
        # Inject floor only; do not call _read_mjcf_with_includes, or inlined child files with full <mujoco> would nest and cause XML_ERROR_MISMATCHED_ELEMENT
        wb = re.search(r"<\s*worldbody[^>]*>", raw, re.IGNORECASE)
        if wb:
            raw = (
                raw[: wb.end()]
                + '\n    <geom name="floor" type="plane" size="10 10 0.1"/>'
                + raw[wb.end() :]
            )

        if mjcf_dir and os.path.isdir(mjcf_dir):
            fd, main_path = tempfile.mkstemp(
                suffix=".xml", prefix="unisis_mjcf_", dir=mjcf_dir
            )
        else:
            fd, main_path = tempfile.mkstemp(suffix=".xml", prefix="unisis_mjcf_")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(raw)
            self.model = mujoco.MjModel.from_xml_path(main_path)
        finally:
            try:
                os.remove(main_path)
            except OSError:
                pass

        self.data = mujoco.MjData(self.model)
        self._built = True

        if self._show_viewer:
            try:
                import mujoco.viewer as mjviewer

                self._viewer = mjviewer.launch_passive(self.model, self.data)
            except Exception as e:
                print(f"[MuJoCo] Viewer launch failed: {e}")

        def _sync_viewer() -> None:
            if getattr(self, "_viewer", None) is not None and self._viewer.is_running():
                self._viewer.sync()

        self.sync_viewer = _sync_viewer
        nu = self.model.nu
        nq = self.model.nq
        if self.entity_refs:
            be = self.entity_refs[0]
            if hasattr(be, "_set_idx"):
                be._set_idx(0)
            if hasattr(be, "_bind_mujoco"):
                # Bind _model/_data even when nu==0 so that mesh collector can work
                be._bind_mujoco(
                    self.model,
                    self.data,
                    actuator_indices=list(range(nu)) if nu > 0 else [],
                    qpos_slice=(0, nq),
                )

    def build(self, **kwargs: Any) -> None:
        if self._built:
            return
        import mujoco

        # Single MJCF path (e.g. franka_demo): no multi-entity merge, read one XML and inject floor only
        if (
            len(self.entity_configs) == 1
            and self.entity_configs[0].get("type") == "mjcf"
        ):
            path = self.entity_configs[0].get("file")
            if path and os.path.isfile(path):
                self._build_single_mjcf_direct(path)
                return

        # First pass: collect <asset>, <tendon>, <actuator> from each MJCF (with includes inlined)
        asset_parts = []
        tendon_parts = []
        actuator_parts = []
        first_mjcf_dir = None
        for cfg in self.entity_configs:
            if cfg.get("type") != "mjcf":
                continue
            path = cfg.get("file")
            if not path or not os.path.isfile(path):
                continue
            mjcf_dir = os.path.dirname(os.path.abspath(path))
            if first_mjcf_dir is None:
                first_mjcf_dir = mjcf_dir
            raw = _read_mjcf_with_includes(path)

            def _resolve_file(match: "re.Match") -> str:
                p = match.group(1)
                if os.path.isabs(p):
                    return match.group(0)
                for sub in ("", "meshes", "mesh", "geometry", "assets"):
                    cand = os.path.normpath(
                        os.path.join(mjcf_dir, sub, p)
                        if sub
                        else os.path.join(mjcf_dir, p)
                    ).replace("\\", "/")
                    if os.path.isfile(cand):
                        return f'file="{cand}"'
                return f'file="{os.path.normpath(os.path.join(mjcf_dir, p)).replace(chr(92), "/")}"'

            try:
                root = ET.fromstring(f"<root>{raw}</root>")
                for el in root.iter():
                    if el.tag.lower() == "asset" and len(el):
                        for c in el:
                            s = ET.tostring(c, encoding="unicode", method="xml")
                            s = re.sub(r'\bfile="([^"]+)"', _resolve_file, s)
                            asset_parts.append(s)
                    if el.tag.lower() == "tendon" and len(el):
                        for c in el:
                            tendon_parts.append(
                                ET.tostring(c, encoding="unicode", method="xml")
                            )
                    if el.tag.lower() == "actuator" and len(el):
                        for c in el:
                            actuator_parts.append(
                                ET.tostring(c, encoding="unicode", method="xml")
                            )
            except ET.ParseError:
                pass
            if not tendon_parts:
                for block in re.finditer(
                    r"<\s*tendon[^>]*>(.*?)<\s*/\s*tendon\s*>",
                    raw,
                    re.DOTALL | re.IGNORECASE,
                ):
                    inner = block.group(1).strip()
                    if inner:
                        tendon_parts.append(inner)
            if not asset_parts:
                # Fallback: regex extract <mesh>, <material>, <texture> from <asset> blocks
                for block in re.finditer(
                    r"<\s*asset[^>]*>(.*?)<\s*/\s*asset\s*>",
                    raw,
                    re.DOTALL | re.IGNORECASE,
                ):
                    inner = block.group(1)
                    for tag in ("mesh", "material", "texture"):
                        for m in re.finditer(rf"<\s*{tag}[^/>]*/>", inner):
                            asset_parts.append(
                                re.sub(r'\bfile="([^"]+)"', _resolve_file, m.group(0))
                            )
                        for m in re.finditer(rf"<\s*{tag}[^>]*>(?!\s*</)", inner):
                            if "/>" in m.group(0):
                                continue
                            end = inner.lower().find(f"</{tag}>", m.end())
                            if end > m.start():
                                s = inner[m.start() : end + len(tag) + 3]
                                asset_parts.append(
                                    re.sub(r'\bfile="([^"]+)"', _resolve_file, s)
                                )
            if not actuator_parts:
                for block in re.finditer(
                    r"<\s*actuator[^>]*>(.*?)<\s*/\s*actuator\s*>",
                    raw,
                    re.DOTALL | re.IGNORECASE,
                ):
                    inner = block.group(1)
                    for m in re.finditer(
                        r"<\s*general\s.*?/>", inner, re.DOTALL | re.IGNORECASE
                    ):
                        act = m.group(0).strip()
                        if "tendon=" not in act and "tendon =" not in act:
                            actuator_parts.append(act)
                    for m in re.finditer(
                        r"<\s*motor\s.*?/>", inner, re.DOTALL | re.IGNORECASE
                    ):
                        actuator_parts.append(m.group(0).strip())
                    for m in re.finditer(
                        r"<\s*position\s.*?/>", inner, re.DOTALL | re.IGNORECASE
                    ):
                        actuator_parts.append(m.group(0).strip())

        if os.environ.get("UNISIS_DEBUG_MJCO_SCENE"):
            print(
                f"[MuJoCo] asset_parts={len(asset_parts)}, tendon_parts={len(tendon_parts)}, actuator_parts={len(actuator_parts)}"
            )
        xml_parts = [
            '<?xml version="1.0" ?>',
            '<mujoco model="unisis">',
        ]

        # Strip class= from asset elements to avoid "unknown default class" when we dropped <default>
        def _strip_class(s: str) -> str:
            return re.sub(r'\s+class="[^"]*"', "", s)

        if asset_parts:
            xml_parts.append("  <asset>")
            xml_parts.extend("    " + _strip_class(p) for p in asset_parts)
            xml_parts.append("  </asset>")
        # Skip tendon-driven actuator if tendon section would break load; omit <tendon> so model loads with 7 arm actuators
        actuator_parts_filtered = [
            p for p in actuator_parts if "tendon=" not in p and "tendon =" not in p
        ]
        if tendon_parts and len(actuator_parts_filtered) == len(actuator_parts):
            xml_parts.append("  <tendon>")
            for p in tendon_parts:
                p = _strip_class(p)
                for line in p.splitlines():
                    xml_parts.append("    " + line)
            xml_parts.append("  </tendon>")
        if actuator_parts_filtered:
            xml_parts.append("  <actuator>")
            xml_parts.extend("    " + _strip_class(p) for p in actuator_parts_filtered)
            xml_parts.append("  </actuator>")
        xml_parts.append("  <worldbody>")
        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_idx = 0
            for cfg in self.entity_configs:
                etype = cfg.get("type", "box")
                pos = cfg.get("position", [0, 0, 0])
                pos_s = " ".join(str(x) for x in pos[:3])
                if etype == "plane":
                    xml_parts.append(
                        '    <geom name="floor" type="plane" size="10 10 0.1"/>'
                    )
                elif etype == "mjcf":
                    path = cfg.get("file")
                    if not path:
                        raise ValueError("mjcf entity requires 'file' in config")
                    inc_name = None
                    if os.path.isfile(path):
                        raw_after_strip = _read_mjcf_with_includes(path)
                        # Include inside worldbody must be a fragment; extract worldbody inner content
                        content = ""
                        try:
                            wrapped = f"<root>{raw_after_strip}</root>"
                            root = ET.fromstring(wrapped)
                            # After inlining includes we may have nested <mujoco>; collect from all worldbody
                            parts = []
                            for wb in root.iter("worldbody"):
                                if wb is not None:
                                    if len(wb):
                                        parts.append(
                                            "".join(
                                                ET.tostring(
                                                    c, encoding="unicode", method="xml"
                                                )
                                                for c in wb
                                            )
                                        )
                                    else:
                                        parts.append((wb.text or ""))
                            content = "".join(parts).strip() if parts else ""
                        except ET.ParseError:
                            pass
                        if not content or not content.strip():
                            match = re.search(
                                r"<\s*worldbody[^>]*>(.*?)<\s*/\s*worldbody\s*>",
                                raw_after_strip,
                                re.DOTALL | re.IGNORECASE,
                            )
                            if match:
                                content = match.group(1).strip()
                        if not content or not content.strip():
                            # strip root mujoco/worldbody and use remainder
                            content = re.sub(
                                r"<\s*mujoco[^>]*>",
                                "",
                                raw_after_strip,
                                count=1,
                                flags=re.IGNORECASE,
                            )
                            content = re.sub(
                                r"<\s*/mujoco\s*>", "", content, flags=re.IGNORECASE
                            )
                            content = re.sub(
                                r"<\s*worldbody[^>]*>",
                                "",
                                content,
                                count=1,
                                flags=re.IGNORECASE,
                            )
                            content = re.sub(
                                r"<\s*/\s*worldbody\s*>",
                                "",
                                content,
                                flags=re.IGNORECASE,
                            )
                            content = content.strip()
                        if not content:
                            # fallback: take first root <body>...</body> as fragment (single-root robot)
                            body_match = re.search(
                                r"<\s*body[^>]*>(.*)",
                                raw_after_strip,
                                re.DOTALL | re.IGNORECASE,
                            )
                            if body_match:
                                rest = body_match.group(0)
                                depth = 0
                                pos = 0
                                while True:
                                    open_m = re.search(
                                        r"<\s*body[^>]*>", rest[pos:], re.IGNORECASE
                                    )
                                    close_m = re.search(
                                        r"<\s*/\s*body\s*>", rest[pos:], re.IGNORECASE
                                    )
                                    if not close_m:
                                        break
                                    if open_m and open_m.start() < close_m.start():
                                        depth += 1
                                        pos += open_m.end()
                                    else:
                                        if depth == 0:
                                            content = rest[
                                                : pos + close_m.end()
                                            ].strip()
                                            break
                                        depth -= 1
                                        pos += close_m.end()
                        content = content.strip() if content else ""
                        if len(content) < 10:
                            preview = raw_after_strip[:500].replace("\n", " ")
                            raise ValueError(
                                f"Could not extract worldbody fragment from MJCF: {path!r}. "
                                "The file must contain a <worldbody>...</worldbody> section with body content. "
                                f"First 500 chars (no newlines): {preview!r}"
                            )
                        # We strip <default>; remove refs that would be unknown
                        content = re.sub(r'\s+childclass="[^"]*"', "", content)
                        content = re.sub(r'\s+class="[^"]*"', "", content)

                        # Avoid "size 0 must be positive" from MuJoCo
                        def _fix_size(m):
                            s = m.group(1)
                            s = re.sub(r"(^|\s)0(\s|$)", r"\g<1>0.001\2", s)
                            return f'size="{s}"'

                        content = re.sub(r'\bsize="([^"]*)"', _fix_size, content)
                        content = re.sub(
                            r"\bsize='([^']*)'",
                            lambda m: _fix_size(m) if "0" in m.group(1) else m.group(0),
                            content,
                        )
                        content = re.sub(r"\bsize=0\b", 'size="0.001"', content)

                        # Mesh geoms without size can get size 0; add default (single-line and multiline)
                        def _add_geom_size(m):
                            block = m.group(0)
                            if "size=" not in block:
                                return block[:-2] + ' size="1 1 1"/>'
                            return block

                        def _add_geom_size_open(m):
                            g = m.group(1)
                            if "size=" not in g:
                                return "<geom " + g + ' size="1 1 1">'
                            return m.group(0)

                        content = re.sub(
                            r"<geom\s.*?/>", _add_geom_size, content, flags=re.DOTALL
                        )
                        content = re.sub(
                            r"<geom\s([^>]*?)>",
                            _add_geom_size_open,
                            content,
                            flags=re.DOTALL,
                        )
                        content = re.sub(r"<geom/>", '<geom size="1 1 1"/>', content)
                        for line in content.splitlines():
                            xml_parts.append("    " + line if line.strip() else "")
                    if not os.path.isfile(path) and path:
                        # path was given but not a file; would have used include with abspath - now skip
                        pass
                    mjcf_idx += 1
                elif etype == "box":
                    size = cfg.get("size", [0.04, 0.04, 0.04])
                    size_s = " ".join(str(x) for x in size[:3])
                    rgba = [1, 0.5, 0.5, 1]
                    if cfg.get("surface_color"):
                        rgba = list(cfg["surface_color"])
                        if len(rgba) < 4:
                            rgba.extend([1.0] * (4 - len(rgba)))
                    rgba_s = " ".join(str(x) for x in rgba[:4])
                    xml_parts.append(f'    <body name="target_box" pos="{pos_s}">')
                    xml_parts.append("      <freejoint/>")
                    xml_parts.append(
                        f'      <geom type="box" size="{size_s}" rgba="{rgba_s}"/>'
                    )
                    xml_parts.append("    </body>")
                else:
                    xml_parts.append(
                        f'    <body name="extra_{len(self.entity_configs)}" pos="{pos_s}">'
                    )
                    xml_parts.append("      <freejoint/>")
                    xml_parts.append('      <geom type="sphere" size="0.05"/>')
                    xml_parts.append("    </body>")
            xml_parts.append("  </worldbody>")
            xml_parts.append("</mujoco>")
            xml_str = "\n".join(xml_parts)
            if os.environ.get("UNISIS_DUMP_MJCO_SCENE"):
                _p = os.path.join(tempfile.gettempdir(), "unisis_mujoco_scene.xml")
                with open(_p, "w") as _f:
                    _f.write(xml_str)
                print(f"[MuJoCo] scene XML written to {_p} (line 184 = geom 69 region)")
            # Write scene where asset paths resolve: first MJCF dir or tmpdir
            if first_mjcf_dir and os.path.isdir(first_mjcf_dir):
                fd, main_path = tempfile.mkstemp(
                    suffix=".xml", prefix="unisis_scene_", dir=first_mjcf_dir
                )
                try:
                    with os.fdopen(fd, "w") as f:
                        f.write(xml_str)
                    self.model = mujoco.MjModel.from_xml_path(main_path)
                finally:
                    try:
                        os.remove(main_path)
                    except OSError:
                        pass
            else:
                main_path = os.path.join(tmpdir, "scene.xml")
                with open(main_path, "w") as f:
                    f.write(xml_str)
                self.model = mujoco.MjModel.from_xml_path(main_path)
            if os.environ.get("UNISIS_DEBUG_MJCO_SCENE"):
                print(
                    f"[MuJoCo] model.nu={getattr(self.model, 'nu', None)}, nq={getattr(self.model, 'nq', None)}"
                )
        self.data = mujoco.MjData(self.model)
        self._built = True

        if self._show_viewer:
            try:
                import mujoco.viewer as mjviewer

                self._viewer = mjviewer.launch_passive(self.model, self.data)
            except Exception as e:
                print(
                    f"[MuJoCo] Viewer launch failed: {e} (on macOS try: mjpython -m examples.unisis_example.franka_demo ...)"
                )

        def _sync_viewer() -> None:
            if getattr(self, "_viewer", None) is not None and self._viewer.is_running():
                self._viewer.sync()

        self.sync_viewer = _sync_viewer

        # Bind entities: assign model, data, actuator/body indices
        nu = self.model.nu
        nq = self.model.nq
        robot_idx = None
        for i, cfg in enumerate(self.entity_configs):
            if cfg.get("type") == "mjcf":
                robot_idx = i
                break
        for i, be in enumerate(self.entity_refs):
            if hasattr(be, "_set_idx"):
                be._set_idx(i)
            if hasattr(be, "_bind_mujoco"):
                if i == robot_idx:
                    # Bind _model/_data even when nu==0 so that mesh collector can work
                    be._bind_mujoco(
                        self.model,
                        self.data,
                        actuator_indices=list(range(nu)) if nu > 0 else [],
                        qpos_slice=(0, nq),
                    )
                else:
                    body_name = (
                        "target_box"
                        if self.entity_configs[i].get("type") == "box"
                        else None
                    )
                    body_id = (
                        mujoco.mj_name2id(
                            self.model, mujoco.mjtObj.mjOBJ_BODY, body_name
                        )
                        if body_name
                        else -1
                    )
                    be._bind_mujoco(self.model, self.data, body_id=body_id)

    def step(self, **kwargs: Any) -> None:
        if not self._built or self.model is None or self.data is None:
            return
        import mujoco

        mujoco.mj_step(self.model, self.data)
        self._step_count = getattr(self, "_step_count", 0) + 1
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def close(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        self.model = None
        self.data = None
        self._built = False


class MuJoCoEngine(BaseEngine):
    """MuJoCo backend: single MjModel/MjData per scene."""

    def __init__(self):
        self._initialized = False
        self._mujoco = None

    def _get_mujoco(self):
        if self._mujoco is None:
            if not _ensure_mujoco():
                raise ImportError("MuJoCo is not available and auto-install failed")
            import mujoco

            self._mujoco = mujoco
        return self._mujoco

    @property
    def name(self) -> str:
        return "mujoco"

    def initialize(self, device: Device = Device.CPU, **kwargs) -> None:
        self._get_mujoco()
        self._initialized = True

    def is_available(self) -> bool:
        return _ensure_mujoco()

    def create_scene(self, **kwargs) -> Any:
        show_viewer = kwargs.get("show_viewer", False)
        return _MuJoCoSceneWrapper(show_viewer=show_viewer)

    def create_entity(
        self, scene: Any, entity_config: dict, set_pose: bool = True
    ) -> Any:
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        entity_id = entity_config.get("id", f"entity_{len(scene.entity_configs)}")
        be = MuJoCoEntity(
            entity_id=entity_id,
            entity_type=entity_config.get("type", "box"),
            position=entity_config.get("position", [0, 0, 0]),
            rotation=entity_config.get("rotation", [1, 0, 0, 0]),
            velocity=entity_config.get("velocity", [0, 0, 0]),
            config={
                k: v
                for k, v in entity_config.items()
                if k not in ["id", "type", "position", "rotation", "velocity"]
            },
            backend_entity=None,
        )
        scene.add_entity_config(entity_config, be)
        return be

    def to_scene_kwargs(
        self,
        camera: Any = None,
        sim_options: Any = None,
        rigid_options: Any = None,
        show_viewer: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        out = dict(kwargs)
        out["show_viewer"] = show_viewer
        return out

    def get_state_collector(self) -> Optional[Any]:
        return MuJoCoStateCollector()

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        return MuJoCoMeshCollector(project_root=project_root)
