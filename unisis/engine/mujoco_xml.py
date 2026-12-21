"""MuJoCo XML/URDF/MJCF construction and macOS viewer launch helpers."""

import hashlib
import logging
import os
import platform
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from unisis.engine.geometry import (
    entity_pose_pos_quat_wxyz as _entity_pose_pos_quat,
)
from unisis.engine.geometry import (
    parse_entity_density as _parse_entity_density,
)
from unisis.engine.geometry import (
    parse_entity_friction as _parse_entity_friction,
)
from unisis.engine.geometry import (
    parse_entity_gravity_compensation as _parse_entity_gravity_compensation,
)
from unisis.engine.geometry import (
    parse_entity_mass as _parse_entity_mass,
)

logger = logging.getLogger(__name__)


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
        env["DYLD_FALLBACK_LIBRARY_PATH"] = f"{lib_dir}:{fb}" if fb else str(lib_dir)
    # Prefer the venv that owns site-packages.
    for parent in site_packages.parents:
        if (parent / "bin" / "python").exists() or (parent / "pyvenv.cfg").exists():
            env["VIRTUAL_ENV"] = str(parent)
            break

    logger.info("macOS: re-exec via %s + %s", real_py, mjpython)
    os.execve(
        str(real_py),
        [str(real_py), str(mjpython), *sys.argv],
        env,
    )


def _ensure_mujoco() -> bool:
    """Pure read-only check whether the ``mujoco`` package can be imported."""
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        return False


def _mjcf_name_prefix(entity_id: Optional[str], index: int) -> str:
    """Stable name prefix so multi-MJCF attaches avoid body/joint/geom collisions."""
    raw = str(entity_id or "").strip() or f"entity{index}"
    safe = re.sub(r"[^0-9A-Za-z_]+", "_", raw).strip("_") or f"entity{index}"
    return f"{safe}__"


def _vec_attr(values: Any, n: int) -> str:
    vals = list(values) if values is not None else []
    while len(vals) < n:
        vals.append(1 if n > 1 else 0)
    return " ".join(str(x if isinstance(x, int) else float(x)) for x in vals[:n])


def entity_config_is_deformable(cfg: Dict[str, Any]) -> bool:
    """True when the entity should be treated as MuJoCo flex / deformable."""
    if str(cfg.get("type", "")).lower() == "flex":
        return True
    return bool(cfg.get("soft") or cfg.get("deformable"))


def flexcomp_xml_from_entity_config(cfg: Dict[str, Any]) -> str:
    """Build a MuJoCo ``<flexcomp>`` XML fragment from a ``type: flex`` entity config."""
    flex = cfg.get("flex") if isinstance(cfg.get("flex"), dict) else {}
    eid = str(cfg.get("id") or "flex")
    kind = str(flex.get("kind") or flex.get("type") or "grid").strip().lower()
    dim = int(flex.get("dim", 3))
    pos = cfg.get("position") or flex.get("pos") or [0.0, 0.0, 0.0]
    attrs: Dict[str, str] = {
        "name": eid,
        "type": kind,
        "dim": str(dim),
        "pos": _vec_attr(pos, 3),
    }
    if flex.get("count") is not None:
        attrs["count"] = _vec_attr(flex.get("count"), 3)
    if flex.get("spacing") is not None:
        attrs["spacing"] = _vec_attr(flex.get("spacing"), 3)
    if flex.get("radius") is not None:
        attrs["radius"] = str(float(flex["radius"]))
    if flex.get("mass") is not None:
        attrs["mass"] = str(float(flex["mass"]))
    if flex.get("rgba") is not None:
        attrs["rgba"] = _vec_attr(flex.get("rgba"), 4)
    mesh_file = flex.get("file") or cfg.get("file")
    if mesh_file:
        attrs["file"] = str(mesh_file)
    if flex.get("euler") is not None:
        attrs["euler"] = _vec_attr(flex.get("euler"), 3)
    if flex.get("cellcount") is not None:
        attrs["cellcount"] = _vec_attr(flex.get("cellcount"), 3)

    el = ET.Element("flexcomp", attrs)
    contact = flex.get("contact") if isinstance(flex.get("contact"), dict) else {}
    if contact:
        ET.SubElement(el, "contact", {str(k): str(v) for k, v in contact.items()})
    else:
        ET.SubElement(el, "contact", {"condim": "3", "selfcollide": "none"})

    elast = flex.get("elasticity") if isinstance(flex.get("elasticity"), dict) else {}
    e_attrs: Dict[str, str] = {}
    for key in (
        "young",
        "poisson",
        "damping",
        "thickness",
        "elastic2d",
        "shear",
        "section",
        "sectionsize",
        "yield",
    ):
        if key in elast and elast[key] is not None:
            val = elast[key]
            e_attrs[key] = _vec_attr(val, 2) if key == "sectionsize" else str(val)
    if "yield" not in e_attrs and flex.get("yield") is not None:
        e_attrs["yield"] = str(flex["yield"])
    if e_attrs:
        ET.SubElement(el, "elasticity", e_attrs)
    return ET.tostring(el, encoding="unicode")


class _MuJoCoXmlBuilderMixin:
    """URDF/MJCF/primitive XML assembly helpers mixed into ``_MuJoCoSceneWrapper``."""

    @staticmethod
    def _dae_to_cached_stl(dae_path: str) -> str:
        stem = os.path.splitext(dae_path)[0]
        for cand in (stem + ".stl", stem + ".STL"):
            if os.path.isfile(cand):
                return cand
        cache_dir = os.path.join(tempfile.gettempdir(), "unisis_mj_mesh_cache")
        os.makedirs(cache_dir, exist_ok=True)
        h = hashlib.sha1(dae_path.encode("utf-8")).hexdigest()[:16]
        out_stl = os.path.join(cache_dir, f"{os.path.basename(stem)}_{h}.stl")
        if not os.path.isfile(out_stl):
            import trimesh

            mesh = trimesh.load(dae_path, force="mesh")
            mesh.export(out_stl)
        return out_stl

    @staticmethod
    def _apply_contact_attrs(cfg: Dict[str, Any], geom_attrs: Dict[str, str]) -> None:
        raw_collision = cfg.get("collision", True)
        has_collision = True if raw_collision is None else bool(raw_collision)
        if not has_collision:
            geom_attrs["contype"] = "0"
            geom_attrs["conaffinity"] = "0"
        mu, mu_t, mu_r = _parse_entity_friction(cfg)
        if mu is not None or mu_t is not None or mu_r is not None:
            sliding = 1.0 if mu is None else mu
            torsional = 0.005 if mu_t is None else mu_t
            rolling = 0.0001 if mu_r is None else mu_r
            geom_attrs["friction"] = f"{sliding} {torsional} {rolling}"

    @classmethod
    def _append_primitive_xml(
        cls, wb: ET.Element, cfg: Dict[str, Any], idx: int
    ) -> Optional[str]:
        etype = str(cfg.get("type", "box")).lower()
        pos, quat = _entity_pose_pos_quat(cfg)
        pos_s = " ".join(str(float(x)) for x in pos[:3])
        quat_s = " ".join(str(float(x)) for x in quat[:4])
        if etype == "plane":
            body_name = str(cfg.get("id") or f"body_{idx}")
            body = ET.SubElement(wb, "body", {
                "name": body_name, "pos": pos_s, "quat": quat_s,
            })
            plane_attrs: Dict[str, str] = {
                "name": f"floor_{idx}",
                "type": "plane",
                "size": "10 10 0.1",
            }
            cls._apply_contact_attrs(cfg, plane_attrs)
            ET.SubElement(body, "geom", plane_attrs)
            return body_name
        body_name = str(cfg.get("id") or f"body_{idx}")
        is_fixed = bool(cfg.get("fixed", False))
        use_mocap = is_fixed or bool(cfg.get("kinematic", False))
        gravcomp = _parse_entity_gravity_compensation(cfg) or 0.0
        body_attrs = {
            "name": body_name,
            "pos": pos_s,
            "quat": quat_s,
            "gravcomp": str(gravcomp),
        }
        if use_mocap:
            body_attrs["mocap"] = "true"
        body_el = ET.SubElement(wb, "body", body_attrs)
        if not use_mocap:
            ET.SubElement(body_el, "freejoint", {"name": f"{body_name}_freejoint"})
        rgba = [1.0, 0.5, 0.5, 1.0]
        if cfg.get("surface_color"):
            rgba = list(cfg["surface_color"])
            if len(rgba) < 4:
                rgba.extend([1.0] * (4 - len(rgba)))
        rgba_s = " ".join(str(float(x)) for x in rgba[:4])
        geom_attrs: Dict[str, str] = {"rgba": rgba_s}
        cls._apply_contact_attrs(cfg, geom_attrs)
        mass = _parse_entity_mass(cfg)
        density = _parse_entity_density(cfg)
        if mass is not None:
            geom_attrs["mass"] = str(mass)
        elif density is not None:
            geom_attrs["density"] = str(density)
        if etype == "box":
            size = cfg.get("size", [0.04, 0.04, 0.04])
            # Unisis box size is full edge lengths; MuJoCo box geom size is half-extents.
            half_s = " ".join(str(max(float(x) * 0.5, 1e-4)) for x in size[:3])
            geom_attrs.update({"type": "box", "size": half_s})
        elif etype == "sphere":
            r = max(float(cfg.get("radius", 0.05)), 1e-4)
            geom_attrs.update({"type": "sphere", "size": str(r)})
        elif etype in ("cylinder", "capsule"):
            r = max(float(cfg.get("radius", 0.05)), 1e-4)
            h = max(float(cfg.get("height", 0.1)) * 0.5, 1e-4)
            geom_attrs.update({"type": etype, "size": f"{r} {h}"})
        else:
            r = max(float(cfg.get("radius", 0.05)), 1e-4)
            geom_attrs.update({"type": "sphere", "size": str(r)})
        ET.SubElement(body_el, "geom", geom_attrs)
        return body_name

    def _urdf_config_to_mjcf_xml(
        self,
        robot_cfg: Dict[str, Any],
        *,
        include_root_pose: bool = True,
        default_integrator: str = "implicitfast",
    ) -> tuple[ET.Element, int, bool]:
        import mujoco

        urdf_path = str(robot_cfg["file"])
        urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
        with open(urdf_path, "r", encoding="utf-8") as f:
            raw = f.read()

        def _fix_mesh(m: "re.Match") -> str:
            fn = re.sub(r"^package://[^/]+/", "", m.group(1))
            resolved = None
            for base in (urdf_dir, os.path.dirname(urdf_dir)):
                cand = os.path.normpath(os.path.join(base, fn))
                if os.path.isfile(cand):
                    resolved = cand
                    break
            if resolved is None:
                resolved = os.path.normpath(os.path.join(urdf_dir, fn))
            if resolved.lower().endswith(".dae") and os.path.isfile(resolved):
                resolved = self._dae_to_cached_stl(resolved)
            return f'filename="{resolved}"'

        raw2 = re.sub(r'filename="([^"]+)"', _fix_mesh, raw)
        raw2 = re.sub(r"<mujoco>.*?</mujoco>", "", raw2, flags=re.DOTALL)
        compiler_tag = (
            '<mujoco><compiler strippath="false" fusestatic="false" '
            'balanceinertia="true" discardvisual="false"/></mujoco>'
        )
        raw2 = re.sub(r"(<robot[^>]*>)", r"\1\n" + compiler_tag, raw2, count=1)

        m_urdf = mujoco.MjModel.from_xml_string(raw2)
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
            tmp_xml = tf.name
        try:
            mujoco.mj_saveLastXML(tmp_xml, m_urdf)
            with open(tmp_xml, "r", encoding="utf-8") as f:
                mjcf_xml = f.read()
        finally:
            try:
                os.remove(tmp_xml)
            except OSError:
                pass

        root = ET.fromstring(mjcf_xml)
        if self._sim_options is not None:
            opt = root.find("option")
            if opt is None:
                opt = ET.SubElement(root, "option")
            dt = getattr(self._sim_options, "dt", None)
            if dt is not None:
                opt.set("timestep", str(float(dt)))
            grav = getattr(self._sim_options, "gravity", None)
            if grav is not None:
                opt.set("gravity", " ".join(str(float(x)) for x in grav[:3]))

        wb = root.find("worldbody")
        assert wb is not None
        r_pos, r_quat = _entity_pose_pos_quat(robot_cfg)
        raw_fixed = robot_cfg.get("fixed")
        r_fixed = (
            bool(robot_cfg.get("use_fixed_base", False))
            if raw_fixed is None
            else bool(raw_fixed)
        )
        wrapper_attrs = {"name": "robot_root_body"}
        if include_root_pose:
            wrapper_attrs["pos"] = " ".join(str(float(x)) for x in r_pos[:3])
            wrapper_attrs["quat"] = " ".join(str(float(x)) for x in r_quat[:4])

        children = list(wb)
        for c in children:
            wb.remove(c)
        wrapper = ET.SubElement(wb, "body", wrapper_attrs)
        if not r_fixed:
            ET.SubElement(wrapper, "freejoint", {"name": "robot_freejoint"})
            if not any(c.tag == "inertial" for c in children):
                ET.SubElement(
                    wrapper,
                    "inertial",
                    {
                        "pos": "0 0 0",
                        "mass": "0.001",
                        "diaginertia": "1e-6 1e-6 1e-6",
                    },
                )
        for c in children:
            wrapper.append(c)
        gravcomp = _parse_entity_gravity_compensation(robot_cfg)
        if gravcomp is not None:
            gc_str = str(gravcomp)
            for b_el in wrapper.iter("body"):
                b_el.set("gravcomp", gc_str)

        raw_urdf_root = ET.fromstring(raw2)
        # MuJoCo's parent filter excludes the world weld group. Preserve URDF
        # adjacent-link filtering even when the robot base is fixed to world.
        # Keep nonadjacent self contacts and contacts with external objects.
        if not robot_cfg.get("enable_adjacent_collision", False):
            contact = root.find("contact")
            if contact is None:
                contact = ET.SubElement(root, "contact")
            for joint in raw_urdf_root.findall("joint"):
                parent, child = joint.find("parent"), joint.find("child")
                if parent is not None and child is not None:
                    ET.SubElement(contact, "exclude", {
                        "body1": parent.attrib["link"],
                        "body2": child.attrib["link"],
                    })

        # URDF has joint limits but no servo gains. Create native servos so
        # explicit controller gains use MuJoCo's implicit damping integration.
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("integrator", default_integrator)
        actuators = root.find("actuator")
        if actuators is None:
            actuators = ET.SubElement(root, "actuator")
        for joint in raw_urdf_root.findall("joint"):
            if joint.get("type") not in ("revolute", "continuous", "prismatic"):
                continue
            jname = joint.attrib["name"]
            attrs = {"name": f"{jname}_pos", "joint": jname, "kp": "150", "kv": "5"}
            limit = joint.find("limit")
            if limit is not None and float(limit.get("effort", "0")) > 0:
                effort = float(limit.attrib["effort"])
                attrs["forcerange"] = f"{-effort} {effort}"
            ET.SubElement(actuators, "position", attrs)

        return root, int(m_urdf.njnt), r_fixed

    def _build_urdf_scene(self, robot_idx: int, urdf_path: str) -> None:
        import mujoco

        del urdf_path
        has_flex = any(entity_config_is_deformable(c) for c in self.entity_configs)
        root, urdf_njnt, r_fixed = self._urdf_config_to_mjcf_xml(
            self.entity_configs[robot_idx],
            include_root_pose=True,
            default_integrator="discrete" if has_flex else "implicitfast",
        )
        wb = root.find("worldbody")
        assert wb is not None

        body_names_by_idx: Dict[int, str] = {}
        has_plane = any(
            str(c.get("type", "")).lower() == "plane" for c in self.entity_configs
        )
        if not has_plane:
            ET.SubElement(
                wb, "geom", {"name": "floor", "type": "plane", "size": "10 10 0.1"}
            )
        for i, cfg in enumerate(self.entity_configs):
            if i == robot_idx:
                continue
            if str(cfg.get("type") or "").lower() == "flex":
                wb.append(ET.fromstring(flexcomp_xml_from_entity_config(cfg)))
            else:
                bname = self._append_primitive_xml(wb, cfg, i)
                if bname:
                    body_names_by_idx[i] = bname

        final_xml = ET.tostring(root, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(final_xml)
        self._init_mink_data()
        self._built = True
        self._launch_viewer()

        def _sync_viewer() -> None:
            if getattr(self, "_viewer", None) is not None and self._viewer.is_running():
                self._viewer.sync()

        self.sync_viewer = _sync_viewer

        nu = self.model.nu
        nq = self.model.nq
        for i, be in enumerate(self.entity_refs):
            if hasattr(be, "_set_idx"):
                be._set_idx(i)
            if not hasattr(be, "_bind_mujoco"):
                continue
            if i == robot_idx:
                root_bid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_root_body"
                )
                be._bind_mujoco(
                    self.model,
                    self.data,
                    actuator_indices=list(range(nu)) if nu > 0 else [],
                    qpos_slice=(0, nq),
                    body_id=int(root_bid),
                    joint_ids=list(range(urdf_njnt + (0 if r_fixed else 1))),
                    mink_configuration=self._mink_configuration,
                    scene_ref=self,
                    is_floating_base=not r_fixed,
                )
            else:
                bname = body_names_by_idx.get(i)
                bid = (
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
                    if bname
                    else -1
                )
                has_free = False
                if bid > 0:
                    jnt = int(self.model.body_jntadr[bid])
                    has_free = jnt >= 0 and int(self.model.jnt_type[jnt]) == int(
                        mujoco.mjtJoint.mjJNT_FREE
                    )
                be._bind_mujoco(
                    self.model,
                    self.data,
                    body_id=int(bid),
                    is_floating_base=has_free,
                    scene_ref=self,
                )
        self._save_initial_snapshot()

    def _partition_entity_configs(self) -> tuple[List[int], List[int]]:
        """Validate entity configs and return ``(urdf_indices, mjcf_indices)``."""
        supported = {
            "urdf",
            "mjcf",
            "body_ref",
            "plane",
            "box",
            "sphere",
            "cylinder",
            "capsule",
            "flex",
        }
        urdf_indices: List[int] = []
        mjcf_indices: List[int] = []
        for i, cfg in enumerate(self.entity_configs):
            kind = str(cfg.get("type") or "").lower()
            if kind not in supported:
                raise NotImplementedError(f"MuJoCo cannot import entity type {kind!r}")
            if kind in ("urdf", "mjcf"):
                path = cfg.get("file")
                if not path or not os.path.isfile(path):
                    raise FileNotFoundError(f"Missing {kind} model: {path!r}")
                (urdf_indices if kind == "urdf" else mjcf_indices).append(i)
        return urdf_indices, mjcf_indices

    @staticmethod
    def _apply_mjcf_gravcomp(spec: Any, cfg: Dict[str, Any]) -> None:
        gravcomp = _parse_entity_gravity_compensation(cfg)
        if gravcomp is None:
            return
        for body in spec.bodies:
            if body != spec.worldbody:
                body.gravcomp = gravcomp

    def _attach_multi_mjcf_entities(
        self, spec: Any, mjcf_indices: List[int]
    ) -> tuple[Dict[int, Dict[str, Any]], List[str], List[int]]:
        """Attach MJCF entities into ``spec`` with unique prefixes and record ownership."""
        return self._attach_articulated_entities(spec, [], mjcf_indices)

    def _attach_articulated_entities(
        self,
        spec: Any,
        urdf_indices: List[int],
        mjcf_indices: List[int],
        *,
        target_integrator: Optional[int] = None,
    ) -> tuple[Dict[int, Dict[str, Any]], List[str], List[int]]:
        """Attach URDF and MJCF entities into ``spec`` with unique prefixes and record ownership."""
        import mujoco

        mjcf_ownership: Dict[int, Dict[str, Any]] = {}
        attached_prefixes: List[str] = []
        child_integrators: List[int] = []
        prepared: List[tuple[int, Any, Any, str, Any, Any]] = []
        urdf_set = set(urdf_indices)
        for i in sorted(urdf_indices + mjcf_indices):
            cfg = self.entity_configs[i]
            if i in urdf_set:
                urdf_root, _, _ = self._urdf_config_to_mjcf_xml(
                    cfg, include_root_pose=False
                )
                child = mujoco.MjSpec.from_string(ET.tostring(urdf_root, encoding="unicode"))
                child_integrators.append(int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST))
            else:
                child = mujoco.MjSpec.from_file(cfg["file"])
                child_integrators.append(int(child.option.integrator))
                if bool(cfg.get("fixed", False)) or bool(cfg.get("kinematic", False)):
                    for jnt in list(child.joints):
                        if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
                            child.delete(jnt)
                self._apply_mjcf_gravcomp(child, cfg)
            for b_idx, body in enumerate(child.bodies):
                if body != child.worldbody and not body.name:
                    body.name = f"anon_body_{b_idx}"
            for j_idx, jnt in enumerate(child.joints):
                if not jnt.name:
                    jnt.name = f"anon_jnt_{j_idx}"
            for a_idx, act in enumerate(child.actuators):
                if not act.name:
                    act.name = f"anon_act_{a_idx}"
            child_native = child.compile()
            prefix = _mjcf_name_prefix(cfg.get("id"), i)
            attached_prefixes.append(prefix)
            pos, quat = _entity_pose_pos_quat(cfg)
            prepared.append((i, child, child_native, prefix, pos, quat))

        resolved_integrator = (
            int(target_integrator)
            if target_integrator is not None
            else (
                int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
                if int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST) in child_integrators
                else int(spec.option.integrator)
            )
        )
        spec.option.integrator = resolved_integrator
        for i, child, child_native, prefix, pos, quat in prepared:
            child.option.integrator = resolved_integrator
            spec.attach(child, prefix=prefix, frame=spec.worldbody.add_frame(pos=pos, quat=quat))
            mjcf_ownership[i] = {
                "prefix": prefix,
                "bodies": [
                    name
                    for b in range(1, child_native.nbody)
                    if (name := mujoco.mj_id2name(child_native, mujoco.mjtObj.mjOBJ_BODY, b))
                ],
                "joints": [
                    name
                    for j in range(child_native.njnt)
                    if (name := mujoco.mj_id2name(child_native, mujoco.mjtObj.mjOBJ_JOINT, j))
                ],
                "actuators": [
                    name
                    for a in range(child_native.nu)
                    if (name := mujoco.mj_id2name(child_native, mujoco.mjtObj.mjOBJ_ACTUATOR, a))
                ],
            }
        return mjcf_ownership, attached_prefixes, child_integrators
