from unisis.engine.sync.wire_serialize import round_state_for_wire, serialize_scene_state


def test_round_pose_and_quat():
    state = {
        "scene_origin_x": 1.23456789,
        "entities": [
            {
                "position": [0.123456789, -2.987654321, 3.141592653],
                "rotation": [0.999999999, 0.000123456, -0.000987654, 0.000111111],
                "color": [0.123456789, 0.5, 0.75, 1.0],
                "idx": 3,
            }
        ],
    }
    rounded = round_state_for_wire(state)
    assert rounded["scene_origin_x"] == 1.2346
    ent = rounded["entities"][0]
    assert ent["position"] == [0.1235, -2.9877, 3.1416]
    assert ent["rotation"] == [1.0, 0.00012, -0.00099, 0.00011]
    assert ent["color"] == [0.1235, 0.5, 0.75, 1.0]
    assert ent["idx"] == 3


def test_serialize_compact_json_line():
    line = serialize_scene_state({"timestamp": 1.23456789, "frame_id": 1})
    assert line.endswith("\n")
    assert " " not in line
    assert '"timestamp":1.2346' in line
