from unisis.synthesis.agent.prompts import system_revise_primitive, user_revise_step

failed_step = {
    "tool": "grasp_object",
    "params": {
        "object_name": "mug_1",
        "pregrasp_offset": 0.08,
        "world_top_inset": 0.015,
    },
}
step_check = {
    "success": False,
    "reason": "GRASP_CONTACT",
    "check": "approach",
    "gripper_object_contact": True,
}

print(system_revise_primitive("grasp_object"))
print(
    user_revise_step(
        {},
        {
            "source_object": "mug_1",
            "target_container": "basket_1",
            "target_region": "contain_region",
        },
        step_index=1,
        failed_step=failed_step,
        step_check=step_check,
        locked_steps=[],
        remaining_steps=[],
        fail_index=1,
        fail_tool="grasp_object",
    )
)
