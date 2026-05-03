from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
)

env = UnisisBaseEnv(
    BaseEnvConfig(
        device=Device.CPU,
        genesis_precision="32",
        show_viewer=True,
    )
)

try:
    env.load_scene_from_yaml("/Users/shiinarikka/Downloads/lab/scene.yaml")
    while True:
        env.step()
finally:
    env.close()
