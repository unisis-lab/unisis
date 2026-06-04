import pytest

from unisis.validation.scene_position import (
    PositionRandomSpec,
    parse_position_spec,
    resolve_position_in_entity_config,
    sample_position_from_entity_config,
    should_randomize_position_on_reset,
)


def test_fixed_list_unchanged():
    spec = parse_position_spec([1.0, 2.0, 3.0])
    assert not spec.has_randomness
    assert spec.sample(entity_id="a") == [1.0, 2.0, 3.0]


def test_per_axis_range():
    spec = parse_position_spec(
        {"x": [0.0, 1.0], "y": 2.0, "z": [3.0, 4.0], "seed": 7}
    )
    assert spec.has_randomness
    a = spec.sample(entity_id="cube", episode_index=0)
    b = spec.sample(entity_id="cube", episode_index=0)
    assert a == b
    assert 0.0 <= a[0] <= 1.0
    assert a[1] == 2.0
    assert 3.0 <= a[2] <= 4.0


def test_min_max_form():
    spec = parse_position_spec({"min": [0, 0, 0], "max": [1, 1, 1], "seed": 1})
    p = spec.sample(entity_id="e", episode_index=0)
    assert all(0.0 <= c <= 1.0 for c in p)


def test_resolve_in_entity_config_backward_compat():
    cfg = {"id": "box", "type": "box", "position": [0.1, 0.2, 0.3]}
    resolve_position_in_entity_config(cfg, entity_id="box")
    assert cfg["position"] == [0.1, 0.2, 0.3]
    assert "position_random" not in cfg


def test_resolve_stores_random_metadata():
    cfg = {
        "id": "cube",
        "position": {"x": [0.5, 0.6], "y": [-0.3, -0.2], "z": 0.8},
    }
    resolve_position_in_entity_config(cfg, entity_id="cube", episode_index=0)
    assert len(cfg["position"]) == 3
    assert cfg["position_random"]["x"] == [0.5, 0.6]
    assert should_randomize_position_on_reset(cfg)


def test_randomize_on_reset_disabled():
    cfg = {
        "position": {"x": [0.0, 1.0], "y": 0.0, "z": 0.0, "randomize_on_reset": False},
    }
    resolve_position_in_entity_config(cfg, entity_id="a")
    assert not should_randomize_position_on_reset(cfg)


def test_sample_from_stored_config():
    cfg = {"position_random": {"x": [1.0, 1.0], "y": [2.0, 2.0], "z": [3.0, 3.0]}}
    assert sample_position_from_entity_config(cfg, entity_id="a") == [1.0, 2.0, 3.0]


def test_invalid_position_raises():
    with pytest.raises(ValueError):
        parse_position_spec([1.0, 2.0])
