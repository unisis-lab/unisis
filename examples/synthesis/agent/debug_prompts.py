from unisis.synthesis.agent.prompts import build_revise_primitive_prompt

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
    "reason": "GRASP_CONTACT",
    "check": "approach",
    "gripper_object_contact": True,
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
)
print(revise_prompt.system)
print(revise_prompt.user)
