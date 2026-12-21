"""Generate standard LIBERO visual assets without changing native rigid inertia.

Run in the native LIBERO profile. Its robosuite base.xml supplies the compiler
contract: native group 0 contributes inertia, group 1 is visual only. Moving
group 0 to the hidden collision group 3 must also move that compiler selection.
This is deliberately not a converter for arbitrary standalone MJCFs, articulated
objects, inherited geom defaults, or the separately edited scene/mirror assets.
"""

import argparse
import importlib.util
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ASSETS_ROOT = Path(__file__).resolve().parents[2] / "assets/libero/assets"
OBJECT_COLLECTIONS = ("stable_hope_objects", "stable_scanned_objects", "turbosquid_objects")


def native_base_path():
    spec = importlib.util.find_spec("robosuite")
    if spec is None or spec.origin is None:
        raise RuntimeError("Use profiles/libero/.venv/bin/python or pass --native-base explicitly")
    return Path(spec.origin).parent / "models/assets/base.xml"


def _native_compiler(base_xml):
    compiler = ET.parse(base_xml).getroot().find("compiler")
    if compiler is None or compiler.get("inertiagrouprange", "").split() != ["0", "0"]:
        raise ValueError("Native base.xml must explicitly select inertia group 0 0")
    if compiler.get("inertiafromgeom", "auto") != "auto":
        raise ValueError("Only the native inertiafromgeom=auto contract is supported")
    return compiler


def visual_tree(source, native_base):
    """Transform an explicitly grouped rigid object using its native compiler."""
    native = _native_compiler(native_base)
    root = ET.parse(source).getroot()
    if root.tag != "mujoco" or root.find("worldbody") is None:
        raise ValueError(f"Not an MJCF object: {source}")
    if any(root.findall(f".//{tag}") for tag in ("default", "include", "joint")):
        raise ValueError(f"Inherited defaults, includes and articulated joints are unsupported: {source}")
    geoms = root.findall(".//geom")
    if not geoms or any(geom.get("group") not in {"0", "1"} for geom in geoms):
        raise ValueError(f"Every source geom must explicitly use native group 0 or 1: {source}")
    if not any(geom.get("group") == "0" for geom in geoms):
        raise ValueError(f"Source has no native inertia group 0: {source}")
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        compiler.tail = root.text or "\n  "
        root.insert(0, compiler)
    if compiler.get("inertiafromgeom", "auto") != "auto":
        raise ValueError(f"Non-native inertiafromgeom override: {source}")
    if compiler.get("inertiagrouprange", "0 0").split() != ["0", "0"]:
        raise ValueError(f"Non-native source inertia group override: {source}")
    if compiler.get("angle", native.get("angle", "degree")) != native.get("angle", "degree"):
        raise ValueError(f"Source angle convention differs from native compiler: {source}")
    # Do not copy native meshdir: each object keeps its own resource locations.
    compiler.set("angle", native.get("angle", "degree"))
    compiler.set("inertiagrouprange", "3 3")
    for geom in geoms:
        if geom.get("group") == "0":
            geom.set("group", "3")
    return root


def _signature(element):
    return element.tag, sorted(element.attrib.items()), tuple(_signature(child) for child in element)


def _check_existing(source, converted, native_base):
    """Do not overwrite a hand-edited visual variant with a generic transform."""
    if not converted.exists():
        return
    expected = visual_tree(source, native_base)
    actual = ET.parse(converted).getroot()
    # Accept the historical conversion that omitted the native compiler selection.
    compiler = actual.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        actual.insert(0, compiler)
    if "angle" not in compiler.attrib:
        compiler.set("angle", _native_compiler(native_base).get("angle", "degree"))
    old_range = compiler.get("inertiagrouprange")
    if old_range not in (None, "3 3"):
        raise ValueError(f"Refusing a custom converted inertia selection: {converted}")
    compiler.set("inertiagrouprange", "3 3")
    if _signature(actual) != _signature(expected):
        raise ValueError(f"Refusing to overwrite a custom visual conversion: {converted}")


def convert_asset(source, output, native_base):
    """Write a conversion, rebasing asset files if output is outside source dir."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError("Output must not overwrite the native source XML")
    root = visual_tree(source, native_base)
    canonical = source.with_name(f"{source.stem}_unisis_visual.xml")
    _check_existing(source, canonical, native_base)
    if source.parent != output.parent:
        compiler = root.find("compiler")
        meshdir = compiler.attrib.pop("meshdir", "")
        texturedir = compiler.attrib.pop("texturedir", "")
        for asset in root.findall("asset/*"):
            if "file" not in asset.attrib:
                continue
            directory = meshdir if asset.tag == "mesh" else texturedir if asset.tag == "texture" else ""
            resource = (source.parent / directory / asset.get("file")).resolve()
            asset.set("file", os.path.relpath(resource, output.parent))
    output.parent.mkdir(parents=True, exist_ok=True)
    xml = ET.tostring(root, encoding="unicode")
    output.write_text("\n".join(line.rstrip() for line in xml.split("\n")))
    return output


def standard_sources(assets_root):
    """Regenerate canonical variants only; mirrored/custom assets stay separate."""
    sources = []
    for collection in OBJECT_COLLECTIONS:
        for converted in sorted((assets_root / collection).glob("*/*_unisis_visual.xml")):
            source = converted.with_name(converted.name.replace("_unisis_visual.xml", ".xml"))
            if source.exists():
                sources.append(source)
    return sources


def validate_visual_asset(asset):
    """Read-only policy preflight; return False for out-of-scope asset variants.

    This needs only the standard library, so the main simulation process does
    not need robosuite installed. Generation still reads the native compiler.
    """
    asset = Path(asset).resolve()
    if asset.parent.parent.name not in OBJECT_COLLECTIONS or not asset.name.endswith("_unisis_visual.xml"):
        return False
    source = asset.with_name(asset.name.replace("_unisis_visual.xml", ".xml"))
    if not source.exists():
        return False  # Separate mirror variants have no canonical source counterpart.
    original = ET.parse(source).getroot()
    geoms = original.findall(".//geom")
    if (
        not geoms
        or any(geom.get("group") not in {"0", "1"} for geom in geoms)
        or any(original.findall(f".//{tag}") for tag in ("default", "include", "joint"))
    ):
        return False
    compiler = ET.parse(asset).getroot().find("compiler")
    if (
        compiler is None
        or compiler.get("inertiagrouprange", "").split() != ["3", "3"]
        or compiler.get("inertiafromgeom", "auto") != "auto"
    ):
        raise ValueError(
            f"LIBERO visual asset lost native inertia-group selection: {asset}. "
            "Regenerate with profiles/libero/.venv/bin/python -m "
            "examples.policies.convert_libero_assets --in-place"
        )
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-base", type=Path, help="Actual robosuite models/assets/base.xml")
    parser.add_argument("--assets-root", type=Path, default=ASSETS_ROOT)
    parser.add_argument("--source", type=Path, action="append", help="Limit conversion to these original XMLs")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output-root", type=Path, help="Separate output tree (asset references are rebased)")
    destination.add_argument("--in-place", action="store_true", help="Regenerate canonical *_unisis_visual.xml files")
    destination.add_argument("--check", action="store_true", help="Read-only compiler check; needs no robosuite")
    args = parser.parse_args(argv)
    assets_root = args.assets_root.resolve()
    sources = [source.resolve() for source in args.source] if args.source else standard_sources(assets_root)
    if not sources:
        raise ValueError("No standard LIBERO source objects found")
    if args.check:
        checked = 0
        for source in sources:
            asset = source.with_name(f"{source.stem}_unisis_visual.xml")
            if validate_visual_asset(asset):
                checked += 1
            elif args.source:
                raise ValueError(f"Explicit source is outside the supported canonical rigid-object contract: {source}")
            else:
                print(f"Skipped unsupported asset: {asset}")
        print(f"Validated native inertia-group selection for {checked} standard objects")
        return
    native_base = args.native_base or native_base_path()
    # Validate the whole batch before writing, including preservation of custom edits.
    for source in sources:
        visual_tree(source, native_base)
        _check_existing(source, source.with_name(f"{source.stem}_unisis_visual.xml"), native_base)
        source.relative_to(assets_root)
    for source in sources:
        relative = source.relative_to(assets_root).with_name(f"{source.stem}_unisis_visual.xml")
        output = assets_root / relative if args.in_place else args.output_root / relative
        print(convert_asset(source, output, native_base))


if __name__ == "__main__":
    main()
