# 数据合成工作进度

本文档用于维护当前数据合成相关工作的进度，重点覆盖操作原语开发和 Libero 任务调试。

## Primitive 开发进度

当前原语入口位于 `unisis/synthesis/utils/api/primitives/`，通过 `unisis.synthesis.utils.api.primitives` 统一导出。

<table>
  <thead>
    <tr>
      <th>原语类别</th>
      <th>API</th>
      <th>说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><code>grasp</code> 抓取操作</td>
      <td><code>grasp_object</code></td>
      <td>抓取某个刚体物体。</td>
    </tr>
    <tr>
      <td><code>grasp_object_link</code></td>
      <td>抓取 articulated object 的指定 link。</td>
    </tr>
    <tr>
      <td rowspan="2"><code>placement</code> 放置操作</td>
      <td><code>put_into_region</code></td>
      <td>将已抓取物体放入目标对象或目标 link 的区域中。</td>
    </tr>
    <tr>
      <td><code>put_on_region</code></td>
      <td>将已抓取物体放到目标对象或目标 link 的区域上。</td>
    </tr>
    <tr>
      <td><code>contact</code> 接触操作</td>
      <td><code>move_to_contact</code></td>
      <td>将已抓取物体移动到与目标对象接触或插入对齐的位置。</td>
    </tr>
    <tr>
      <td rowspan="2"><code>articulation</code> 关节物体操作</td>
      <td><code>approach_articulation</code></td>
      <td>移动到 articulated link 的推/接触准备位姿。</td>
    </tr>
    <tr>
      <td><code>execute_articulation</code></td>
      <td>执行 articulated link 的推、拉或绕 hinge 转动动作。</td>
    </tr>
    <tr>
      <td rowspan="2"><code>pose</code> 位姿移动</td>
      <td><code>move_to_pose</code></td>
      <td>将末端执行器移动到世界坐标下的绝对位姿。</td>
    </tr>
    <tr>
      <td><code>move_relative_pose</code></td>
      <td>基于当前末端位姿做相对移动。</td>
    </tr>
    <tr>
      <td rowspan="2"><code>joint</code> 机器人关节移动</td>
      <td><code>move_joint_pose</code></td>
      <td>将机器人指定关节移动到目标 qpos。</td>
    </tr>
    <tr>
      <td><code>move_joint_relative_pose</code></td>
      <td>在当前 qpos 基础上对指定机器人关节做相对移动。</td>
    </tr>
    <tr>
      <td rowspan="2"><code>gripper</code> 夹爪操作</td>
      <td><code>open_gripper</code></td>
      <td>打开夹爪，并可解绑已绑定物体。</td>
    </tr>
    <tr>
      <td><code>close_gripper</code></td>
      <td>关闭夹爪，可施加抓取力并绑定物体。</td>
    </tr>
  </tbody>
</table>

### 抓取原语：`grasp.py`

- `grasp_object(env, name, grasp_kwargs=None)`：对指定刚体对象生成抓取候选，规划到 pre-grasp 位姿，再沿笛卡尔路径推进到 grasp 位姿；执行完成后夹爪仍保持打开，通常需要接 `close_gripper(...)`。
- `grasp_object_link(env, object_name, link_name, grasp_kwargs=None)`：对 articulated object 的指定 link 做同样的抓取规划，适合抓抽屉、按钮、门等局部结构。

可用 engine：

- `world_center_up`：世界坐标系 top-down 抓取，适合从物体上方中心抓。可调 `world_top_inset`、`closing_axis`，其中 `closing_axis` 当前支持 `world_x`、`world_y`、`object_x`、`object_y`、`object_short_axis`、`object_long_axis`（物体轴相关选项会将局部轴投影到世界水平面；short/long 按局部 XY AABB 尺寸选择）。
- `local_aabb`：基于物体局部 AABB 的面抓取，适合手动指定抓取方向和中心偏移。可调 `local_aabb_direction`、`local_aabb_surface_offset`、`local_aabb_center_offset`、`local_aabb_approach_rotation_deg`。
- `obb`：基于 oriented bounding box 生成多方向抓取候选。可调 `obb_surface_offset`。
- `surface_sampling`：从 mesh surface 随机采样抓取候选。可调 `surface_sample_count`、`surface_candidate_count`、`surface_fixed_width`、`surface_inset`。
- `center_up`：简单的上方中心抓取，主要用于基础 smoke test，当前没有额外 context 参数。

常用参数：

- 顶层：`num_waypoints`、`grasp_context`、`grasp_engine`。
- `grasp_context`：`budget`、`pregrasp_offset`、`width_clearance`、`max_gripper_width`、`min_gripper_width`、`random_seed`、`dedup_pos_tol`、`dedup_rot_tol_deg`、`dedup_width_tol`。
- `grasp_engine`：格式为 `{engine_name: {"init": {...}, "context": {...}}}`；当前 grasp engine 基本通过 `context` 调参。


### 放置原语：`placement.py`

- `put_into_region(env, grasped_object_name, target_object_name, region=None, target_link_name=None, placement_kwargs=None)`：把已抓取物体放入目标对象或目标 link 的区域中。
- `put_on_region(env, grasped_object_name, target_object_name, region=None, target_link_name=None, placement_kwargs=None)`：把已抓取物体放到目标对象或目标 link 的区域上。

可用 engine：

- `site`：从目标 asset 的 MJCF site 读取显式区域；当传入 `region` 时默认使用。`init` 可调 `max_tilt_deg`、`snap_on_to_mesh`。
- `support_surface`：从目标 mesh 的朝上支撑面推断放置区域；`put_on_region` 且未传 `region` 时默认使用。`init` 可调 `max_tilt_deg`、`height_tol`。
- `container_volume`：从目标 mesh 近似推断内部容器区域；`put_into_region` 且未传 `region` 时默认使用。`init` 可调 `wall_margin_ratio`。

常用参数：

- `region`：显式区域名，如 `cook_region`、`heating_region`。
- `target_link_name`：对 articulated object 的指定 link 放置。
- `placement_kwargs`：`budget`、`preplace_offset`、`approach_step_size`、`num_waypoints`、`settle_steps`、`clearance`、`bottom_clearance`、`xy_offset`、`approach_axis`、`object_anchor`、`object_orientation`、`debug_set_object_goal_pose`、`placement_engine`。
- `approach_axis`：支持 `+x/-x/+y/-y/+z/-z`，也支持 `region_x` 这类 region frame 轴或三维向量。
- `object_anchor`：当前支持 `bottom_center`、`center`。
- `object_orientation`：可通过 `{"object_axis": ..., "target_axis": ...}` 指定物体局部轴对齐到目标轴。

### 接触原语：`contact.py`

- `move_to_contact(env, grasped_object_name, target_object_name, target_link_name=None, contact_mode="axis_to_hole", max_approach_distance=0.5, grasped_shape_engine=None, target_shape_engine=None, contact_kwargs=None, ee_servo=1, debug_set_object_contact_pose=False)`：保持当前抓取关系，将已抓取物体移动到与目标对象或目标 link 接触的位置；当前主要用于 axis-to-hole 类插入或对齐接触。

可用 engine：

- `axis_to_hole`：当前唯一支持的 `contact_mode`，内部使用 `AxisToHoleContactEngine`。

常用参数：

- `target_link_name`：目标对象的指定 link。
- `max_approach_distance`：最大接近距离。
- `grasped_shape_engine`、`target_shape_engine`：形状提取或形状推断配置，目前作为 metadata 传给 contact engine。
- `contact_kwargs`：`precontact_offset`、`approach_step_size`、`num_waypoints`、`ee_pos_tol`、`ee_rot_tol_deg`、`ee_servo_iters`、`ee_servo_gain`、`ee_servo_correction_limit`、`ee_servo_settle_steps`。
- `ee_servo`：pre-contact 阶段末端伺服修正轮数。
- `debug_set_object_contact_pose`：调试时直接把物体设置到 contact pose。

### Articulation 原语：`articulation.py`

- `approach_articulation(env, target, link=None, articulation_kwargs=None)`：移动末端到 articulated link 的推/接触准备位姿，并可继续推进到接触点；当前 approach 只支持 `push` engine。
- `execute_articulation(env, target, link=None, articulation_kwargs=None)`：在已经接触或准备好的基础上执行 articulated link 动作，如直线推拉或绕 hinge 转动。

可用 engine：

- approach 阶段：`push`。
- execute 阶段：`push`、`hinge`。

常用参数：

- 顶层：`articulation_context`、`articulation_engine`。
- `articulation_context`：`budget`、`num_waypoints`、`gripper_width`。
- `push` approach context：`direction`、`frame`、`offset`、`contact_point`、`face_percentile`、`approach_style`、`approach_direction`、`closing_axis`、`closing_axis_frame`、`closing_axis_angle_deg`、`closing_axis_rotation_deg`、`approach_rotation_deg`、`step_size`。
- `push` execute context：`direction`、`frame`、`distance`、`step_size`、`hold_orientation`。
- `hinge` execute context：`joint`、`target_joint_position`、`angle_deg`、`angle_rad`、`axis`、`axis_point`、`frame`、`step_size`、`hold_orientation`。


### 位姿移动原语：`pose.py`

- `move_to_pose(env, position=None, orientation=None, grasped_object_name=None)`：规划末端执行器到世界坐标下的绝对位姿；`orientation` 可传 Euler XYZ 角度或 WXYZ 四元数。
- `move_relative_pose(env, position=None, orientation=None, frame="world", planner="cartesian_push", grasped_object_name=None)`：基于当前末端位姿做相对移动，可选世界坐标或手爪坐标；适合撤离、微调、直线推入等动作。

可调参数：

- `position`：绝对位置或相对位移，shape 为 `(3,)`。
- `orientation`：Euler XYZ 角度 `(3,)` 或 WXYZ 四元数 `(4,)`。
- `frame`：`world` 或 `hand`。
- `planner`：`cartesian_push` 或 `plan`。
- `grasped_object_name`：规划时可作为 attached entity 传入。

### 关节移动原语：`joint.py`

- `move_joint_pose(env, joint_targets, num_waypoints=20, control_mode="position")`：将机器人指定关节移动到目标 qpos。
- `move_joint_relative_pose(env, joint_deltas, num_waypoints=20, control_mode="position")`：在当前 qpos 基础上对指定关节加 delta。

可调参数：

- `joint_targets` / `joint_deltas`：`{joint_name: value}`。
- `num_waypoints`：插值路径点数量。
- `control_mode`：执行路径时的控制模式。

### 夹爪原语：`gripper.py`

- `open_gripper(env, gripper_width=None, bound_object=None)`：打开夹爪；如果传入 `bound_object`，会先解除此前与末端执行器的绑定约束。
- `close_gripper(env, grasp_force=None, pre_force_steps=500, post_force_steps=200, gripper_width=None, bound_object=None)`：关闭夹爪，可选持续施加抓取力；如果传入 `bound_object`，会在关闭后把物体绑定到末端执行器，用于提高 Genesis 中抓取稳定性。

可调参数：

- `gripper_width`：目标指尖开口宽度，`None` 表示完全打开或关闭。
- `grasp_force`：夹爪施加的力。
- `pre_force_steps`、`post_force_steps`：施力前后的仿真步数。
- `bound_object`：需要绑定或解绑的对象名。


## Libero 调试进度

当前已调试任务集中在 `libero_10`。目前已完成三个。

### `examples/synthesis/libero/libero_10`

#### `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml.py`

任务名：turn on the stove and put the moka pot on it。

调用原语：

- `grasp_object_link`：抓取 `flat_stove_1.button`。
- `close_gripper`：夹住 stove button。
- `move_joint_relative_pose`：旋转机器人 `joint7`，用于拨动/按压 stove button。
- `open_gripper`：释放 button。
- `grasp_object`：抓取 `moka_pot_1`。
- `close_gripper`：夹住 moka pot。
- `put_on_region`：将 moka pot 放到 `flat_stove_1` 的 `cook_region`。
- `open_gripper`：释放 moka pot。
- `move_relative_pose`：末端向上撤离。

#### `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.yaml.py`

任务名：put the black bowl in the bottom drawer of the cabinet and close it。

调用原语：

- `grasp_object`：抓取 `akita_black_bowl_1`。
- `close_gripper`：夹住并绑定 black bowl。
- `put_into_region`：将 black bowl 放入 `white_cabinet_1.cabinet_bottom`。
- `open_gripper`：释放并解绑 black bowl。
- `move_relative_pose`：末端向上撤离。
- `open_gripper`：关闭抽屉前确保夹爪打开。
- `approach_articulation`：移动到 `white_cabinet_1.cabinet_bottom` 的推抽屉接触位姿，使用 `push` approach engine。
- `execute_articulation`：沿指定方向推动底部抽屉关闭，使用 `push` execute engine。

#### `KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.yaml.py`

任务名：put the yellow and white mug in the microwave and close it。

调用原语：

- `grasp_object`：抓取 `white_yellow_mug_1`。 这里是横向抓取把手方便放入微波炉。
- `close_gripper`：夹住并绑定 mug。
- `move_relative_pose`：抓取后先做一次相对位姿调整。
- `put_into_region`：将 mug 放入 `microwave_1` 的 `heating_region`，并通过 `object_orientation` 调整物体朝向。
- `open_gripper`：释放并解绑 mug。
- `move_relative_pose`：末端分两步撤离微波炉内部。
- `approach_articulation`：移动到 `microwave_1.microdoorroot` 的关门接触位姿，使用 `push` approach engine。
- `execute_articulation`：通过 `hinge` execute engine 将 `microjoint` 推到目标关节位置 `0.0`。
- `open_gripper`：关门后打开夹爪。
