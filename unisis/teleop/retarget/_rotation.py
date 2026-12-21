"""Shared wxyz quaternion math; keep retargeter smoothing and axis conventions identical."""

import numpy as np


def _quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        next_index, last_index = (index + 1) % 3, (index + 2) % 3
        scale = 2.0 * np.sqrt(
            1.0
            + matrix[index, index]
            - matrix[next_index, next_index]
            - matrix[last_index, last_index]
        )
        quaternion = np.zeros(4)
        quaternion[index + 1] = 0.25 * scale
        quaternion[0] = (
            matrix[last_index, next_index] - matrix[next_index, last_index]
        ) / scale
        quaternion[next_index + 1] = (
            matrix[next_index, index] + matrix[index, next_index]
        ) / scale
        quaternion[last_index + 1] = (
            matrix[last_index, index] + matrix[index, last_index]
        ) / scale
    return quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)


def _matrix_from_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=float)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    start = np.asarray(first, dtype=float)
    end = np.asarray(second, dtype=float)
    dot = float(np.clip(np.dot(start, end), -1.0, 1.0))
    if dot < 0.0:
        end, dot = -end, -dot
    if dot > 0.9995:
        result = start + fraction * (end - start)
        return result / max(float(np.linalg.norm(result)), 1e-12)
    angle = float(np.arccos(dot))
    result = (
        np.sin((1.0 - fraction) * angle) * start + np.sin(fraction * angle) * end
    ) / np.sin(angle)
    return result / max(float(np.linalg.norm(result)), 1e-12)
