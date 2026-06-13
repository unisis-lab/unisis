from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.libero.libero_common import execute_libero_task, main
from unisis.synthesis.utils import UnisisBaseEnv

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_90/LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray.yaml"


def run_task(env: UnisisBaseEnv) -> None:
    execute_libero_task(env, SCENE_YAML)


if __name__ == "__main__":
    main(SCENE_YAML)
