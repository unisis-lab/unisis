"""
MuJoCo backend: one MjModel/MjData per scene, entities bound after build.
"""

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device
from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector


def ensure_mjpython_macos() -> None:
    """On macOS, re-exec under ``mjpython`` so ``launch_passive`` can open a window.

    Plain ``python`` / ``uv run python`` cannot host MuJoCo's Cocoa viewer.
    uv venvs also need the *resolved* CPython binary (not ``.venv/bin/python``)
    so ``libpython`` resolves next to that interpreter.

    No-op when already running under mjpython, or when not on Darwin.
    """
    if platform.system() != "Darwin":
        return
    try:
        import mujoco
        import mujoco.viewer as mjviewer
    except ImportError:
        return
    if getattr(mjviewer, "_MJPYTHON", None) is not None:
        return

    candidates: list[Path] = []
    exe_dir = Path(sys.executable).resolve().parent
    candidates.append(exe_dir / "mjpython")
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        candidates.append(Path(venv) / "bin" / "mjpython")
    site_packages = Path(mujoco.__file__).resolve().parent.parent
    for parent in site_packages.parents:
        cand = parent / "bin" / "mjpython"
        if cand.is_file():
            candidates.append(cand)
            break
    which = shutil.which("mjpython")
    if which:
        candidates.append(Path(which))

    mjpython = next((p for p in candidates if p.is_file()), None)
    if mjpython is None:
        raise RuntimeError(
            "MuJoCo viewer on macOS needs mjpython. "
            "From the repo: uv run python examples/teleop/realsense/"
            "realsense_franka_mujoco_cube.py"
        )

    # uv: .venv/bin/python is a shim; mjpython must dlopen the real CPython.
    real_py = Path(os.path.realpath(sys.executable))
    if not real_py.is_file():
        raise RuntimeError(f"Cannot resolve real Python for mjpython: {sys.executable}")

    env = os.environ.copy()
    # Editable installs need the repo root; .pth finders are not applied via
    # a raw PYTHONPATH entry the same way as site-packages.
    repo_root = Path(__file__).resolve().parents[2]
    path_parts = [str(repo_root), str(site_packages)]
    if env.get("PYTHONPATH"):
        path_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(path_parts)
    lib_dir = real_py.parent.parent / "lib"
    if lib_dir.is_dir():
        fb = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        env["DYLD_FALLBACK_LIBRARY_PATH"] = (
            f"{lib_dir}:{fb}" if fb else str(lib_dir)
        )
    # Prefer the venv that owns site-packages.
    for parent in site_packages.parents:
        if (parent / "bin" / "python").exists() or (parent / "pyvenv.cfg").exists():
            env["VIRTUAL_ENV"] = str(parent)
            break

    print(f"[MuJoCo] macOS: re-exec via {real_py} + {mjpython}", flush=True)
    os.execve(
        str(real_py),
        [str(real_py), str(mjpython), *sys.argv],
        env,
    )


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

    def __init__(self, show_viewer: bool = False, key_callback=None):
        self.entity_configs: List[Dict[str, Any]] = []
        self.entity_refs: List[Any] = []  # MuJoCoEntity placeholders
        self.model = None
        self.data = None
        self._built = False
        self._show_viewer = show_viewer
        self._viewer = None
        self._step_count = 0
        self._mink_configuration = None
        self._key_callback = key_callback
        # Teleop key flags filled by launch_passive key_callback (SPACE/X/V/Z…).
        self.key_down: Dict[str, bool] = {}

    def add_entity_config(self, config: dict, backend_entity: Any) -> None:
        self.entity_configs.append(config)
        self.entity_refs.append(backend_entity)

    def is_key_down(self, name: str) -> bool:
        return bool(self.key_down.get(str(name).lower(), False))

    def _make_key_callback(self):
        user_cb = self._key_callback

        def _cb(key: int) -> None:
            # GLFW key codes used by mujoco.viewer key_callback.
            mapping = {
                32: "space",  # GLFW_KEY_SPACE
                90: "z",
                88: "x",
                86: "v",
                71: "g",
                85: "u",
                70: "f",
                66: "b",
                73: "i",
                74: "j",
                75: "k",
                76: "l",
                79: "o",
            }
            name = mapping.get(int(key))
            if name is not None:
                # Toggle-style: treat callback fires as press edges; hold via sticky.
                self.key_down[name] = not self.key_down.get(name, False)
                if name == "space":
                    # Hold semantics: callback often fires on press only; keep True until
                    # a second press releases (viewer has no key-up in all builds).
                    pass
            if user_cb is not None:
                try:
                    user_cb(key)
                except Exception:
                    pass

        return _cb

    def _launch_viewer(self) -> None:
        if not self._show_viewer or self.model is None or self.data is None:
            return
        ensure_mjpython_macos()
        try:
            import mujoco.viewer as mjviewer

            self._viewer = mjviewer.launch_passive(
                self.model,
                self.data,
                key_callback=self._make_key_callback(),
            )
        except Exception as e:
            raise RuntimeError(
                f"MuJoCo viewer failed to open: {e}. "
                "On macOS use: uv run mjpython <script.py>"
            ) from e

    def _bind_robot_entity(self) -> None:
        import mujoco

        nu = self.model.nu
        nq = self.model.nq
        if not self.entity_refs:
            return
        robot_idx = 0
        for i, cfg in enumerate(self.entity_configs):
            if cfg.get("type") == "mjcf":
                robot_idx = i
                break
        for i, be in enumerate(self.entity_refs):
            if hasattr(be, "_set_idx"):
                be._set_idx(i)
            if not hasattr(be, "_bind_mujoco"):
                continue
            cfg = self.entity_configs[i] if i < len(self.entity_configs) else {}
            etype = cfg.get("type")
            if i == robot_idx and etype == "mjcf":
                be._bind_mujoco(
                    self.model,
                    self.data,
                    actuator_indices=list(range(nu)) if nu > 0 else [],
                    qpos_slice=(0, nq),
                    mink_configuration=self._mink_configuration,
                    scene_ref=self,
                )
                continue
            body_name = cfg.get("mujoco_body") or cfg.get("id")
            if not body_name:
                continue
            body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, str(body_name)
            )
            if body_id < 0:
                continue
            be._bind_mujoco(self.model, self.data, body_id=int(body_id))

    def _init_mink_data(self) -> None:
        """Prefer Mink Configuration.data so IK and mj_step share one MjData."""
        import mujoco

        try:
            import mink
        except ImportError:
            self.data = mujoco.MjData(self.model)
            self._mink_configuration = None
            return
        self._mink_configuration = mink.Configuration(self.model)
        self.data = self._mink_configuration.data

    def _build_single_mjcf_direct(self, path: str) -> None:
        """Read a single MJCF (e.g. Franka) directly, inject floor only, no multi-entity merge. Do not inline includes to avoid nested mujoco and XML_ERROR_MISMATCHED_ELEMENT."""
        import mujoco

        mjcf_dir = os.path.dirname(os.path.abspath(path))
        with open(path, "r") as f:
            raw = f.read()
        # Skip injecting a second floor when the MJCF already declares one.
        has_floor = bool(
            re.search(r'name="floor"', raw, re.IGNORECASE)
            or re.search(r'type="plane"', raw, re.IGNORECASE)
        )
        if not has_floor:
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

        self._init_mink_data()
        self._built = True
        self._launch_viewer()

        def _sync_viewer() -> None:
            if getattr(self, "_viewer", None) is not None and self._viewer.is_running():
                self._viewer.sync()

        self.sync_viewer = _sync_viewer
        self._bind_robot_entity()

    def build(self, **kwargs: Any) -> None:
        if self._built:
            return
        import mujoco

        # Single MJCF (+ optional body_ref entities for freejoint props in that XML).
        mjcf_cfgs = [c for c in self.entity_configs if c.get("type") == "mjcf"]
        other_ok = all(
            c.get("type") in ("mjcf", "body_ref") for c in self.entity_configs
        )
        if len(mjcf_cfgs) == 1 and other_ok and self.entity_configs:
            path = mjcf_cfgs[0].get("file")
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
        self._init_mink_data()
        self._built = True
        self._launch_viewer()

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
                    be._bind_mujoco(
                        self.model,
                        self.data,
                        actuator_indices=list(range(nu)) if nu > 0 else [],
                        qpos_slice=(0, nq),
                        mink_configuration=self._mink_configuration,
                        scene_ref=self,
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

        # Keep articulated arm joints under position/IK control while free objects
        # and the gripper tendon actuator integrate normally.
        for joint_id in range(self.model.njnt):
            if self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
            if "finger" in jname:
                continue
            address = int(self.model.jnt_dofadr[joint_id])
            width = (
                3
                if self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL
                else 1
            )
            self.data.qvel[address : address + width] = 0.0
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
        self._mink_configuration = None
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
        key_callback = kwargs.get("key_callback")
        return _MuJoCoSceneWrapper(
            show_viewer=show_viewer, key_callback=key_callback
        )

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

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        from unisis.sensors.adapters import mujoco as mujoco_sensors

        sensor_type = str(config.get("type", "camera")).strip().lower() or "camera"
        if sensor_type == "tactile":
            return mujoco_sensors.create_entity_tactile(scene, entity, config)
        return mujoco_sensors.create_entity_camera(scene, entity, config)

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        from unisis.sensors.adapters import mujoco as mujoco_sensors

        del scene
        if str(config.get("type", "")).strip().lower() == "tactile":
            return mujoco_sensors.read_entity_tactile(backend_sensor, config)
        return mujoco_sensors.read_entity_camera(backend_sensor, config)

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        from unisis.sensors.adapters import mujoco as mujoco_cameras

        return mujoco_cameras.create_scene_camera(scene, config)

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        from unisis.sensors.adapters import mujoco as mujoco_cameras

        del scene
        return mujoco_cameras.read_scene_camera(backend_camera, config)
