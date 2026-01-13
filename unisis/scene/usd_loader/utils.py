from typing import Any, Union

import numpy as np
from pxr import Gf


def gf_quat_to_array(quat: Any) -> np.ndarray:
    """
    Convert a Gf quaternion (Quatf, Quatd, Quath) to a numpy array (w, x, y, z).

    The quaternion is represented as (w, x, y, z) where w is the real part
    and (x, y, z) is the imaginary (vector) part.

    Args:
        quat: A Gf.Quatf, Gf.Quatd, Gf.Quath or similar quaternion object.

    Returns:
        np.ndarray: A float64 array of shape (4,) with values (w, x, y, z).

    Raises:
        ValueError: If the input is not a valid quaternion type.
    """
    if quat is None:
        raise ValueError("quat cannot be None")

    # Try methods first (works for all quaternion types)
    try:
        real = float(quat.GetReal())
        imag = quat.GetImaginary()
        if imag is not None:
            # imag is a Vec3f/Vec3d/Vec3h, access by index
            try:
                imag_x = float(imag[0])
                imag_y = float(imag[1])
                imag_z = float(imag[2])
                return np.array([real, imag_x, imag_y, imag_z], dtype=np.float64)
            except (TypeError, IndexError, KeyError):
                pass
        raise ValueError(f"Could not extract imaginary part from {imag}")
    except (AttributeError, TypeError):
        pass  # Try property access next

    # Try property access
    try:
        real = float(quat.real)
        imag = quat.imaginary
        if imag is not None:
            # imag is a Vec3f/Vec3d/Vec3h, access by index
            try:
                imag_x = float(imag[0])
                imag_y = float(imag[1])
                imag_z = float(imag[2])
                return np.array([real, imag_x, imag_y, imag_z], dtype=np.float64)
            except (TypeError, IndexError, KeyError):
                pass
        raise ValueError(f"Could not extract imaginary part from {imag}")
    except (AttributeError, TypeError):
        pass

    raise ValueError(
        f"Unable to parse quaternion from type {type(quat).__name__}. "
        f"Expected Gf.Quatf, Gf.Quatd, Gf.Quath or similar."
    )


def gf_vec_to_array(vec: Any, expected_len: int = 3) -> np.ndarray:
    """
    Convert a Gf vector (Vec2f, Vec3f, Vec4f, etc.) to a numpy array of floats.

    Args:
        vec: A Gf.Vec2f, Gf.Vec3f, Gf.Vec4f or similar vector object.
        expected_len: The expected length; if shorter, pad with 0.0. Default 3 (for Vec3).

    Returns:
        np.ndarray: A float64 array of shape (expected_len,).
    """
    if vec is None:
        return np.zeros(expected_len, dtype=np.float64)

    # Try to access components by index (e.g., [0], [1], [2])
    try:
        items = [float(vec[i]) for i in range(expected_len)]
        return np.array(items, dtype=np.float64)
    except (TypeError, KeyError, IndexError):
        pass

    raise ValueError(
        f"Unable to parse vector from type {type(vec).__name__}. "
        f"Expected Gf.Vec2f, Gf.Vec3f, Gf.Vec4f or similar."
    )


def gf_matrix_to_array(matrix: Any, shape: Union[tuple, None] = None) -> np.ndarray:
    """
    Convert a Gf matrix to a numpy array.

    For a 4x4 matrix, returns a float64 array of shape (4, 4).
    If shape is not specified, attempts to infer from the type name or returns a 1D flattened array.

    Args:
        matrix: A Gf.Matrix4f, Gf.Matrix4d, Gf.Matrix3f, or similar matrix object.
        shape: Optional tuple (rows, cols) for reshaping. If None, tries to auto-detect.

    Returns:
        np.ndarray: A float64 array with matrix data.

    Raises:
        ValueError: If the input is not a valid matrix type.
    """
    if matrix is None:
        raise ValueError("matrix cannot be None")

    data = None

    # Try GetArray() if available
    try:
        if hasattr(matrix, "GetArray"):
            arr = matrix.GetArray()
            # GetArray returns a sequence-like object, try to convert to floats
            try:
                data = np.array(
                    [float(arr[i]) for i in range(len(arr))], dtype=np.float64
                )
            except (TypeError, IndexError):
                # Try index access
                items = []
                for i in range(16):  # Assume max 4x4 matrix
                    try:
                        items.append(float(arr[i]))
                    except (IndexError, TypeError):
                        break
                if items:
                    data = np.array(items, dtype=np.float64)
    except Exception:
        pass

    # Try row-wise index access
    if data is None:
        try:
            items = []
            # Assume square matrix, try up to 4x4
            max_dim = 4
            for i in range(max_dim):
                try:
                    row = matrix[i]
                    for j in range(max_dim):
                        try:
                            items.append(float(row[j]))
                        except (TypeError, IndexError, KeyError):
                            break
                except (TypeError, IndexError, KeyError):
                    if i == 0:
                        # If we can't access [0], matrix format is not row-based
                        break
            if items:
                data = np.array(items, dtype=np.float64)
        except (TypeError, ValueError):
            pass

    if data is None:
        raise ValueError(
            f"Unable to parse matrix from type {type(matrix).__name__}. "
            f"Expected Gf.Matrix3f, Gf.Matrix4f, Gf.Matrix3d, Gf.Matrix4d or similar."
        )

    # Auto-detect shape if not provided
    if shape is None:
        type_name = type(matrix).__name__
        if "Matrix4" in type_name:
            shape = (4, 4)
        elif "Matrix3" in type_name:
            shape = (3, 3)
        elif "Matrix2" in type_name:
            shape = (2, 2)
        # else: keep as 1D

    # Reshape if needed
    if shape is not None:
        try:
            data = data.reshape(shape)
        except ValueError:
            # If reshape fails, return flattened
            pass

    return data


def gf_to_array(value: Any) -> np.ndarray:
    """
    Auto-detect and convert a Gf type to a numpy array.

    Supports:
      - Quaternions (Quatf, Quatd, Quath) -> shape (4,)
      - Vectors (Vec2f, Vec3f, Vec4f, etc.) -> shape (N,)
      - Matrices (Matrix3f, Matrix4f, etc.) -> shape (M, N) or (M*N,)
      - Scalars (int, float) -> shape (1,)
      - None -> empty array

    Args:
        value: Any Gf type or scalar value.

    Returns:
        np.ndarray: A float64 numpy array.
    """
    if value is None:
        return np.array([], dtype=np.float64)

    # Scalar types
    if isinstance(value, (int, float, bool)):
        return np.array([float(value)], dtype=np.float64)

    # Check type name for quaternion
    type_name = type(value).__name__
    if "Quat" in type_name:
        return gf_quat_to_array(value)

    # Check type name for matrix
    if "Matrix" in type_name:
        return gf_matrix_to_array(value)

    # Check type name for vector
    if "Vec" in type_name:
        # Try to infer expected length from the name (e.g., Vec3f -> 3)
        import re

        match = re.search(r"Vec(\d+)", type_name)
        if match:
            expected_len = int(match.group(1))
            return gf_vec_to_array(value, expected_len=expected_len)
        else:
            # Default to 3 for generic Vec types
            return gf_vec_to_array(value, expected_len=3)

    # Give up and wrap as-is
    return np.array([value], dtype=object)
