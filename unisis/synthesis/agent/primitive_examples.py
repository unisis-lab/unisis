"""Few-shot parameter revision examples referenced by primitive specs."""

from __future__ import annotations

PUT_INTO_REGION_REVISION_EXAMPLES = (
    (
        "Lower preplace_offset when preflight reports PREPLACE_POSE_UNREACHABLE:\n"
        '{"grasped_object_name":"alphabet_soup_1","target_object_name":"basket_1",'
        '"bottom_clearance":0.12,"preplace_offset":0.08}'
    ),
    (
        "Raise preplace_offset when descent collides with the container rim:\n"
        '{"grasped_object_name":"black_bowl_1","target_object_name":"wooden_cabinet_1",'
        '"region":"example_region","bottom_clearance":0.01,"preplace_offset":0.15}'
    ),
    (
        "When failure reason is XY_OFFSET, nudge placement in the target region "
        "horizontal plane with xy_offset [dx, dy]. Use when the default center is "
        "too far to reach (shift toward the robot) or a small region must fit "
        "multiple objects (shift to a free corner/slot):\n"
        '{"grasped_object_name":"tomato_sauce_1","target_object_name":"basket_1",'
        '"bottom_clearance":0.12,"preplace_offset":0.1,"xy_offset":[-0.03,0.02]}'
    ),
)

PUT_ON_REGION_REVISION_EXAMPLES = (
    (
        "Place at an explicit world goal point on a support surface. Copy goal_point "
        "verbatim from resolved_hint; omit region:\n"
        '{"grasped_object_name":"remote_control","target_object_name":"coffee_table",'
        '"bottom_clearance":0.004,"preplace_offset":0.12,'
        '"placement_engine":{"point_goal":{"init":{"snap_goal_to_mesh":true},'
        '"context":{"goal_point":[-0.06,0.08,0.5413]}}}}'
    ),
    (
        "Place a bowl on a plate using the inferred support surface. Omit region "
        "when the plate has no MJCF site:\n"
        '{"grasped_object_name":"black_bowl_1","target_object_name":"plate_1",'
        '"bottom_clearance":0.01,"preplace_offset":0.1}'
    ),
    (
        "Place a moka pot on a stove cook region:\n"
        '{"grasped_object_name":"moka_pot_1","target_object_name":"flat_stove_1",'
        '"region":"cook_region","bottom_clearance":0.01,"preplace_offset":0.1}'
    ),
    (
        "Raise preplace_offset when the arm collides during descent onto a tall "
        "support surface:\n"
        '{"grasped_object_name":"wine_bottle_1","target_object_name":"wooden_cabinet_1",'
        '"bottom_clearance":0.01,"preplace_offset":0.15}'
    ),
    (
        "When failure reason is XY_OFFSET, nudge placement in the target region "
        "horizontal plane with xy_offset [dx, dy]. Use when the default center is "
        "too far to reach (shift toward the robot) or a small support area must "
        "fit multiple objects (shift to a free spot on the plate/tray):\n"
        '{"grasped_object_name":"black_bowl_1","target_object_name":"plate_1",'
        '"bottom_clearance":0.01,"preplace_offset":0.1,"xy_offset":[0.04,-0.02]}'
    ),
)

GRASP_OBJECT_REVISION_EXAMPLES = (
    (
        "Simple top-down grasp for cans/boxes with easy top access. Use "
        "world_center_up when the object can be grasped from above and only "
        "needs a small downward top inset:\n"
        '{"object_name":"alphabet_soup_1","grasp_engine":"world_center_up",'
        '"pregrasp_offset":0.15,"world_top_inset":0.03}'
    ),
)
