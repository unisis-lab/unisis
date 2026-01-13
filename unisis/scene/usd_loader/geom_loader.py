from pxr import Gf, Usd, UsdGeom
from utils import *


def load_xform(prim: Usd.Prim) -> dict:
    """
    Detect and extract the xform operations from a given USD prim.

    If prim is an Xformable, return a dictionary containing:
      - 'ops': a dict mapping unique op keys to the corresponding UsdGeom.XformOp
      - 'op_order': a list of op keys in order, for reconstruction
      - 'matrix': the composed local transformation matrix (Gf.Matrix4d)
      - 'resets': whether the xform stack needs to be reset (bool)

    If prim is invalid or not Xformable, return an empty ops dict, empty op_order, and identity matrix.

    Args:
        prim (Usd.Prim): The prim to detect and extract xform operations from.

    Returns:
        dict: A dictionary containing 'ops', 'op_order', 'matrix', and 'resets'.
    """

    xformable = UsdGeom.Xformable(prim)
    if not xformable:
        return {"ops": {}, "op_order": [], "matrix": Gf.Matrix4d(1.0), "resets": False}
    ordered_ops = xformable.GetOrderedXformOps() or []
    if not ordered_ops:
        return {"ops": {}, "op_order": [], "matrix": Gf.Matrix4d(1.0), "resets": False}
    ops_dict: dict = {}
    op_order: list = []
    for op in ordered_ops:
        key = op.GetName()
        ops_dict[key] = gf_to_array(op.Get())
        op_order.append(key)

    # Compute composed matrix and resets flag using the ops
    try:
        result = xformable.GetLocalTransformation(ordered_ops, Usd.TimeCode.Default())
    except TypeError:
        result = xformable.GetLocalTransformation(Usd.TimeCode.Default())

    if isinstance(result, tuple):
        matrix = result[0]
        resets = bool(result[1]) if len(result) > 1 else False
    else:
        matrix = result
        resets = False

    return {"ops": ops_dict, "op_order": op_order, "matrix": matrix, "resets": resets}
