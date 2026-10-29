from types import SimpleNamespace

import torch

from unisis.engine.data.collectors.state_genesis import GenesisStateCollector
from unisis.engine.entities.type import TypeRecognizer


def test_state_stream_uses_genesis_simulated_time_without_scene_t():
    scene = SimpleNamespace(
        sim=SimpleNamespace(cur_step_global=75),
        entities=[],
        get_time=lambda: torch.tensor([0.0, 0.15]),
    )
    state = GenesisStateCollector(TypeRecognizer()).collect_state(scene)
    assert abs(state["timestamp"] - 0.15) < 1e-6
    assert state["frame_id"] == 75
    assert state["entities"] == []
