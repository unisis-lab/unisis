from unisis.synthesis.agent.prompts import (
    append_llm_output_language,
    build_revise_primitive_prompt,
    system_revise_primitive,
)

failed_primitive = {
    "tool": "grasp_object",
    "params": {
        "object_name": "mug_1",
        "pregrasp_offset": 0.08,
        "world_top_inset": 0.015,
    },
}
primitive_check = {
    "success": False,
    "reason": "GRASP_PREFLIGHT_FAILED",
    "preview_reason": "GRASP_CONTACT",
    "message": (
        "grasp_object preview pose failed before executing the full primitive. "
        "After grasp_object motion completed, end-effector link 'hand' is in contact with object 'mug_1'."
    ),
    "candidate_points": {
        "grasp_center_pos": [0.45, 0.12, 0.062],
        "pregrasp_center_pos": [0.45, 0.12, 0.142],
    },
    "pose_sequence_debug": {
        "pregrasp": {
            "target_ee_pose": {
                "pos": [0.45, 0.12, 0.102],
                "quat": [0.7071, 0.0, 0.7071, 0.0],
            },
            "actual_ee_pose": {
                "pos": [0.449, 0.119, 0.103],
                "quat": [0.707, 0.0, 0.7072, 0.0],
            },
            "pose_error": {
                "pos_err": [-0.001, -0.001, 0.001],
                "pos_err_norm_m": 0.0017,
                "rot_err_deg": 0.02,
            },
        },
        "grasp": {
            "target_ee_pose": {
                "pos": [0.45, 0.12, 0.022],
                "quat": [0.7071, 0.0, 0.7071, 0.0],
            },
            "actual_ee_pose": {
                "pos": [0.448, 0.119, 0.024],
                "quat": [0.707, 0.0, 0.7072, 0.0],
            },
            "pose_error": {
                "pos_err": [-0.002, -0.001, 0.002],
                "pos_err_norm_m": 0.003,
                "rot_err_deg": 0.03,
            },
        },
    },
}

revise_prompt = build_revise_primitive_prompt(
    {},
    {
        "source_object": "mug_1",
        "target_container": "basket_1",
        "target_region": "contain_region",
    },
    primitive_index=1,
    failed_primitive=failed_primitive,
    primitive_check=primitive_check,
    locked_primitives=[],
    remaining_primitives=[],
    fail_index=1,
    fail_tool="grasp_object",
    scene_before={
        "object": {
            "name": "mug_1",
            "position": [0.45, 0.12, 0.03],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "obb": {"length_m": 0.082, "width_m": 0.082, "height_m": 0.105},
        },
        "eef": {
            "position": [0.42, 0.1, 0.28],
            "quaternion_wxyz": [0.0, 1.0, 0.0, 0.0],
        },
    },
    scene_after={
        "object": {
            "name": "mug_1",
            "position": [0.451, 0.121, 0.031],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "eef": {
            "position": [0.449, 0.119, 0.052],
            "quaternion_wxyz": [0.0, 1.0, 0.0, 0.0],
        },
    },
)
print(
    append_llm_output_language(
        system_revise_primitive(failed_primitive["tool"]),
        "zh",
        phase="primitive_revise",
    )
)
print()
print(revise_prompt.user)
