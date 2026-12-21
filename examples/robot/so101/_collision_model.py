"""Preserve the SO101 jaw cavity with shared convex collision parts.

Whole-jaw convex hulls fill the grasping space. Visual meshes, joints and inertia
remain authored; only the two jaw collision meshes are decomposed.
"""
import copy
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

from examples.robot.so101.joint_control import MODEL

JAW_MESHES = ("wrist_roll_follower_so101_v1.stl", "moving_jaw_so101_v1.stl")


def collision_model(cache=Path("outputs/so101-pick-place/model")):
    sources = [MODEL.parent / "assets" / name for name in JAW_MESHES]
    digest = hashlib.sha256(b"coacd-threshold0.05-hulls16-seed0-mcts50-v2" + MODEL.read_bytes())
    for source in sources:
        digest.update(source.read_bytes())
    folder = cache.resolve() / digest.hexdigest()[:16]
    output = folder / "so101.urdf"
    if output.is_file():
        return output

    import coacd
    import trimesh

    folder.mkdir(parents=True, exist_ok=True)
    root = ET.parse(MODEL).getroot()
    for mesh in root.iter("mesh"):
        mesh.set("filename", str((MODEL.parent / mesh.get("filename")).resolve()))
    coacd.set_log_level("warn")
    for link in root.findall("link"):
        for collision in list(link.findall("collision")):
            mesh = collision.find("geometry/mesh")
            if mesh is None or Path(mesh.get("filename")).name not in JAW_MESHES:
                continue
            source = Path(mesh.get("filename"))
            original = trimesh.load(str(source), force="mesh")
            parts = coacd.run_coacd(coacd.Mesh(original.vertices, original.faces),
                                    threshold=0.05, max_convex_hull=16, mcts_iterations=50, seed=0)
            if not parts:
                raise RuntimeError(f"No collision parts generated for {source}")
            for i, (vertices, faces) in enumerate(parts):
                part = folder / f"{source.stem}-{i}.obj"
                trimesh.Trimesh(vertices, faces, process=False).export(str(part))
                item = copy.deepcopy(collision)
                item.find("geometry/mesh").set("filename", str(part))
                link.append(item)
            link.remove(collision)
            print(f"[collision] {source.name}: {len(parts)} convex parts", flush=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output
