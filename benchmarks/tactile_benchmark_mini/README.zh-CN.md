# Unisis 触觉 Benchmark（迷你版）— 中文说明

本文档与 `README.md` 互补：**聚焦如何通过 YAML 声明「场景 + 具身检测任务」、离线/在线评测如何工作、以及扩展时与引擎的契约**。实现代码在 `unisis.validation`（`ValidationEngine`、`evaluate_trajectory`、`materialize_scene`、条件解析、信号原语）。

更细的 API 说明见仓库内 [`unisis/validation/README.md`](../../unisis/validation/README.md)；轨迹字段与录制见同目录 [`TRAJECTORY.md`](./TRAJECTORY.md)。

---

## 1. 这个迷你 benchmark 在做什么

面向**以触觉为主、规则可声明**的评测脚手架，覆盖：

- **任务是否完成**（成功判据 + 连续保持步数）
- **过程安全**（硬失败 `fail_if`、可选告警 `warn_if`）
- **阶段里程碑**（`stages`，用于组合成功条件或事后分析）

设计取向：**协议化**（人写 YAML）、**触觉为一等信号**（不只看位姿/夹爪）、**任务与场景可打成一个 bundle 文件**便于复现。

---

## 2. 端到端思路（不看代码也能把握全局）

```mermaid
flowchart LR
  subgraph yaml [Bundle YAML]
    scene[scene 块]
    task[task 块]
  end
  VE[ValidationEngine.from_yaml]
  MS[materialize_scene]
  SIM[Unisis 仿真]
  REC[轨迹录制 每步 dict]
  EV[evaluate_trajectory]

  yaml --> VE
  VE --> MS
  MS --> SIM
  SIM --> REC
  VE --> EV
  REC --> EV
```

1. **`ValidationEngine.from_yaml(path)`** 调用 `load_bundle`：若存在顶层 `scene:` 与 `task:`，则同时得到 `SceneSpec` + `TaskSpec`；若 YAML 根上直接是任务字段（含 `success`）且无独立 `task:`，也会当作任务文档解析。
2. **`materialize_scene(sim, …)`** 按 `scene.entities` 逐个 `add_entity`，再 `create_scene` / 挂传感器 / `build_scene`。非绝对路径的 `file:` 相对于 **该 YAML 文件所在目录** 解析；`file_preset:`（如 `franka`）仍走项目内资产解析。
3. **评测**不绑死仿真：只要你能提供 `list[dict]`，每步字典里具备任务 `signals` 所需字段即可。本目录的 teleop demo 通过 `Unisis.enable_trajectory_recording` 把 **`object_pos`**、**触觉**、**夹爪** 等写入每步记录，最后 `engine.evaluate_trajectory(steps)`。

---

## 3. Bundle YAML 顶层结构（`schema: unisis.validation/v1`）

当前 `bundles/` 下示例均为 **bundle**：根级一行模式声明 + `scene:` + `task:`。

| 顶层键 | 含义 |
|--------|------|
| `schema` | 须为 `unisis.validation/v1`（任务块内无 `schema` 时默认等同此版本） |
| `scene` | 可选；仿真场景配方（实体、传感器、相机、求解器选项等） |
| `task` | 任务定义：`signals`、`stages`、`success`、`safety`、`termination` |

**纯任务 YAML**（仅有成功/安全条件、无 `scene`）也可被 `load_task_yaml` / `load_bundle`（根上含 `success` 且无 `task:` 键）加载，用于离线只评轨迹；本目录示例以 bundle 为主。

---

## 4. `scene:` 块语法规则（结合 `bundles/` 中全部示例）

### 4.1 通用子块

- **`camera`**：`camera_pos`、`camera_lookat`、`camera_fov`、`max_FPS` 等（由引擎转成内部相机配置）。
- **`sim_options`**：如 `dt`、`gravity`。
- **`rigid_options`**：如 `iterations`、`constraint_timeconst`、`tolerance`（与 Genesis 刚体求解相关）。
- **`create_scene`**：`show_viewer`、`enable_unity_sync`、`auto_build` 等；CLI（如 demo 的 `-v` / `--client`）可覆盖 viewer 与 Unity 同步标志。

### 4.2 `entities:` 列表

每一项是一张 **`add_entity` 用的字典**，至少包含：

- **`id`**：字符串，全局唯一；后续传感器、`TrajectoryEntityBinding`、脚本里的 `--track` 都引用它。
- **`type`**：如 `plane`、`mjcf`、`mesh`、`sphere`（以引擎支持的类型为准）。

常见字段（示例中出现过）：

- **位姿**：`position`（3 元组）、`rotation`（四元数 `[w,x,y,z]`，与项目其余处一致）。
- **网格**：`file`（相对 YAML 目录或绝对路径）、`scale`（均匀标量或 `[sx, sy, sz]`）、`fixed`、`rho`（密度）、`surface_color`（RGB）。
- **MJCF 机器人**：`file_preset: franka` 或显式 `file`；`use_fixed_base`。
- **几何体**：如 `sphere` 的 `radius`。

**示例差异**：多数 bundle 里机器人紧跟地面再摆件；剪刀场景里是托盘、道具、再机器人（原因见对应 YAML 注释）。新建场景时建议先对照示例排列，再按需调整。

### 4.3 `sensors:` 列表

- **`entity_id`**：挂到哪个实体（本目录示例多为 `robot_franka`）。
- **`alias`**：可选；触觉 demo 里普遍用 `left` / `right`，与轨迹录制里 `tactile={"left": handle, …}` 的键一致。
- **`config`**：传给 `add_entity_sensor`；本示例中 `type: tactile` 下含 `link`、`layout: grid_on_plane`、`grid_lo` / `grid_hi`、`normal`、`nx` / `ny`、`probe_radius`、系数与 `draw_debug` 等。

若当前 Genesis 构建不含触觉依赖，`materialize_scene` 在 `tactile_fallback=True`（默认）时可能 **跳过触觉传感器并告警**，此时基于触觉的条件在评测中会表现为「信号为 NaN、比较为假」，见 §7.1。

---

## 5. `task:` 块语法规则

### 5.1 元信息与终止

- **`name`**、**`description`**：字符串；描述不参与判定，仅作文档。
- **`termination`**：
  - **`max_steps`**：离线评测时最多扫描的步数（截断轨迹）；在线 demo 里常用来限制仿真循环上限。
  - **`stop_on_unsafe`**：若为 `true`，一旦任一 `fail_if` 在当前步为真，立即返回，`termination_reason` 为 `unsafe`。
  - **`success_hold_steps`**：成功条件需 **连续** 满足的步数；任一步不满足则 streak 清零（见下一节）。

### 5.2 `signals:`（别名 → 原语）

格式为 **扁平字典**：

- 键：在本任务条件里使用的 **短名**（如 `mean_press_left`、`obj_height`）。
- 值：字符串，必须是 `unisis.validation.signals` 中 **已注册的原语名**，例如 `tactile.mean_norm_left`、`object.height`。

也支持 **`primitive:`** 嵌套写法（见 `spec._normalize_signals`），等价于字符串原语。

**与 `object.height` 绑定的实体（必填）**：只要 `signals` 里出现原语 **`object.height`**，任务里 **必须** 声明：

- **`tracked_entity_id`**：字符串，与 **`scene.entities[].id`** 之一一致，表示「高度判据对应的是哪一个刚体」（默认/文档上的主目标）。
- **`tracked_entity_allowlist`**：字符串列表，可选；若省略则等同于 `[tracked_entity_id]`。多目标 teleop（如换杯子、换塔层）时，列出 **所有合法** 的实体 id；轨迹每一步会带 `tracked_entity_id` 字段，必须与列表一致且 **全程不变**，否则评测返回 `termination_reason=invalid_tracked_entity`。

`object.height` 读每步的 **`object_pos` 的 z**；**录制**时仍用 `TrajectoryEntityBinding(entity_id=<与上同>, key="object_pos")`，并在 `TrajectoryConfig.tracked_entity_id` 里写入相同字符串，这样离线评测能核对「没有张冠李戴」。若轨迹里 **完全没有** `tracked_entity_id` 字段（旧数据），则仍按任务 YAML 的 `tracked_entity_id` 做上下文，但无法从数据本身证明绑定正确。

### 5.3 `stages:`

- **`stages` 在文件里的上下顺序不代表运行时先后顺序**；各阶段独立判断，`when` 满足即记为达成。若需要「阶段 B 必须在阶段 A 达成之后」，在 B 的 `when` 中加入对 A 的 `stage.reached`（见第 6 节）。  
- **单任务抓取**里，`stages` 通常用作并列里程碑（曾满足过某组条件则保持为已达成），再在 `success` 里与高度等条件组合。  
- **连续多帧才算满足**：用条件里的 `for N steps` 与 `termination.success_hold_steps`（见 §5.1、§6.5）。  

---

有序列表；每一项：

- **`name`**：阶段名，供条件 `stage.reached: <name>` 使用。
- **`when`**：与 `success` / `safety` 相同的条件 DSL（见第 6 节）。

阶段一旦在某步被判定为达成，会在后续步中 **保持为已达成**（粘性），不要求重复满足 `when`。

### 5.4 `success:`

根条件通常为 `all:` 列表，组合 **阶段已到达** + **标量阈值** 等。需配合 `termination.success_hold_steps` 理解时间语义。

### 5.5 `safety:`

- **`fail_if`**：列表，元素为条件；触发则 `unsafe=True`，且默认提前终止评测（见 `stop_on_unsafe`）。
- **`warn_if`**：可选；触发则记录 warning 字符串，**不**默认终止。

---

## 6. 条件 DSL（conditions）

### 6.1 字符串叶节点（YAML 里最常见）

模式：

```text
<signal_alias>: <op> <value> [for <N> steps]
```

- **`<signal_alias>`**：必须在 `task.signals` 里定义。
- **`<op>`**：`>`、`>=`、`<`、`<=`、`==`、`=`、`!=`。
- **`for N steps`**：可选，表示含当前帧在内 **连续 N 帧** 都要满足该不等式（`N` 默认为 1）。

示例（与 `bundles/*.yaml` 一致）：

```yaml
"mean_press_left: > 1e-06"
"grip_balance: < 0.00015 for 3 steps"
```

### 6.2 结构化字典（等价能力）

```yaml
signal: mean_press_left
op: gt
value: 0.0001
hold_steps: 5
```

`op` 需为 `gt|ge|lt|le|eq|ne`。

### 6.3 逻辑组合

```yaml
when:
  all:
    - "a: > 0"
    - "b: < 1"
  # 或 any:
```

### 6.4 阶段谓词

```yaml
stage.reached: safe_grasp
```

### 6.5 时间语义小结（与 `demo_temporal_semantics.py` 意图一致）

- **阶段 / 安全 / 成功** 的每一个标量条件都可带 **`for N steps`**，含义是 **向后看连续 N 个时间步**（含当前步）都满足。
- **Episode 级成功** 额外要求：`success` 整体为真需 **连续** `success_hold_steps` 帧；和单条条件自己的 `for N steps` 是**两档计时**：一条管**这一条不等式**要连稳多久，另一条管**整段成功**要连稳多久。

> **配套示例**：`runners/demo_temporal_semantics.py` 读取 `bundles/demo_temporal_spike.yaml`（离线、无仿真），用于演示 `for N steps` 与 `success_hold_steps` 的差别。

---

## 7. 内置信号原语（`task.signals` 右侧可写名字）

**「L2」**：触觉 `displacement` 每一行三个分量先算 \(\sqrt{d_x^2 + d_y^2 + d_z^2}\)，就是这一格的**向量长度**，再拿去平均或取最大。

| 原语名 | 含义（概要） |
|--------|----------------|
| `object.height` | `object_pos[2]`；缺省或长度不足则 0 |
| `tactile.mean_norm_left` / `tactile.mean_norm_right` | 该侧各触点 **欧几里得长度**取平均；无数据则为 **NaN** |
| `tactile.max_norm_any` | 左右所有触点 **欧几里得长度** 的全局最大；全无则为 **NaN** |
| `tactile.balance_lr` | 左右均值差的绝对值；任一侧 NaN 则为 NaN |
| `tactile.mean_norm_combined` | 左右均值平均 |
| `gripper.closure` | 若步内有 `gripper_closure` 用它；否则由 `gripper_width` 与可选开/闭宽度归一化到 `[0,1]` |
| `time.step` | `step` 字段（浮点） |

扩展新标量：**在 `unisis.validation.signals` 的 `default_signal_registry` 注册**，再在 YAML `signals` 里映射别名。

### 7.1 触觉数值从哪里来、算什么单位

**对照源码时它叫什么**  

Genesis 里这类触觉叫 **`ElastomerDisplacement`**（弹性体、用接触几何去估「位移场」）。输入是仿真里的**刚体碰撞**：两个物体贴在一起时，引擎会算「互相嵌进去多深」。在 Genesis 的配置里，和这种深度相关的上限（例如 `dilate_max_delta`、`shear_max_delta`）用的单位是**米**，和场景里桌子、机械臂的尺寸同一套单位。另外还有一批系数（如 `dilate_coefficient`），管的是「离接触点多远还会影响多少」，本身是比例，不带牛顿之类的单位。推导细节见 FOTS 那篇论文，代码在仓库的 `Genesis/genesis/options/sensors/tactile.py` 和 `Genesis/genesis/engine/sensors/kinematic_tactile.py`。

**仿真吐出来的一帧长什么样**  

每帧是一个 **`displacement` 矩阵，N 行 3 列**：一行对应指尖上布的一个触觉采样点；三列是在**那一根手指连杆自己的坐标系**里的 \(x,y,z\) 分量。也就是说：**不是**直接给你「多少牛」「多少帕」。

**评测里 YAML 拿去比的是什么数**  

本仓库在 `signals.py` 里做的事很简单：对每一行的三个数算 \(\sqrt{d_x^2+d_y^2+d_z^2}\)，相当于这一格的「合成长度」；再在左手、右手上取平均（`mean_norm_left/right`），或在所有格里取最大（`max_norm_any`）。所以你写在 YAML 里的门槛，比的是**这些长度**，不是压力。

**人话总结**  

- 就是：**仿真根据「碰上了、嵌多深、碰在哪儿」算出一堆小向量，再量每个向量有多长；夹得紧，长度往往变大，但这不是测力计的读数。**  
- `mean_press`、`max_press` 这种**别名只是起名习惯**，别以为单位是压强。  
- **和真机力的换算**：本仓库、本协议**都没有内置**「一牛顿等于多少这个数」。要和真机对齐，只能走下面 7.2 那种标定，不能在这里抄一个「标准答案」。

更细的量纲推导请对照你所用的 **Genesis 版本** 及上文引用的源码与论文。

### 7.2 仿真触觉阈值与真机如何对齐（标定步骤）

目标不是「把牛顿抄进 YAML」，而是：**同一套叙事（鸡蛋多紧会出事、积木多紧算稳抓）在真机和你承认的风险档上对齐后，仿真里的 `mean_norm` / `max_norm_any` 该落在哪一段**，从而 YAML 里的数有出处、可复测。

**0）先冻结「算的是什么」**  

对齐前固定四样，否则后面全白做：**Genesis / Unisis 版本**、触觉 YAML 里 **`dilate_coefficient` / `probe_radius` / 网格范围** 不动、任务里你用来判的 **原语别名**（例如盯住 `max_press_any`）、**仿真时间步长**大致一致。动任何一样，标定表要重做。

**1）真机：只用两种典型物就够了（鸡蛋 + 积木）**  

- 用**同一套关夹策略**（同一程序或同一套「按到第几秒停」），各跑若干次。  
- **每一帧或固定频率**记下你能稳定拿到的 **代理量**：最常见是 **夹爪/关节电机电流或力矩估计**（几乎不花钱）；若有一路便宜 **FSR / 指尖力**更好，但不是必须。  
- **事件怎么钉时间**：用 **慢动作录像** 或肉眼，在录像时间轴上标出你认为的档，例如鸡蛋：**「再闭就明显要完蛋」**、**「刚碎或刚变形过度」**；积木：**「刚夹稳、能抬」**、**「再闭就打滑或过分」**。把事件时间对齐到日志时间戳（差一帧也行，写在记录里）。

**2）仿真：用同一叙事取样**  

- 在同一策略下录轨迹（`tactile.left/right.displacement` 已有），用**同一套** `signals.py` 里公式离线算出每步的 `max_norm_any`（或你 YAML 里用的那个别名）。  
- 在**与真机事件同一叙事**的帧上读仿真标量，记作 \(S\)（例如「鸡蛋危险前」对应的 `max_norm_any` 峰值区间、「积木稳抓」对应的区间）。

**3）对齐怎么「算进来」**  

- **只有事件、没有连续真力**：就得到**几条档位的 \(S\) 区间**（标定表的一列）。鸡蛋任务的 `fail_if` 上界调到「低于真机危险叙事对应的 \(S\)」；积木任务的档比鸡蛋**宽裕**一截——两任务 **YAML 分开写数**，旁边用一行注释写 **标定日期 + Genesis commit**。这就是「算进来」：不是单位换算，是**把真机事件的秩序嵌到仿真标量的秩序上**。  
- **有连续代理 \(R\)（电流等）且和 \(S\) 看起来单调**：在同一批实验上取 \((R, S)\)，用**分段线性或两段直线**拟合，得到「真机电流 \(R\) 对应仿真 \(S\) 哪一段」；以后审数据可以先看 \(R\) 是否进危险区，再看仿真是否一致。**YAML 仍写 \(S\)**，拟合式写在内部标定 README 或表格里，不把牛顿写进协议。  
- **换仿真版本 / 改触觉系数**：旧表作废，从步骤 1 重跑；否则「对齐」是空话。

标定完成后，宜在仓库或随任务 YAML 注明 **日期、Genesis/Unisis 版本、触觉配置摘要**，便于他人用相同环境复现。

---

## 8. 离线评测算法顺序（每仿真步对应轨迹一步）

对 `evaluate_trajectory(task, trajectory)`，对 `i = 0 … min(len(traj), max_steps)-1` 依次：

1. 根据本步及历史信号序列，更新 **尚未达成** 的 `stages`（已达成阶段跳过）。
2. 评估 **`fail_if`**：若任一为真，标记 `unsafe`，若 `stop_on_unsafe` 则立即返回 `termination_reason=unsafe`。
3. 评估 **`warn_if`**：累积去重警告字符串。
4. 评估根 **`success`**：若为真则 `success_streak++`，否则清零；若 streak ≥ `success_hold_steps`，返回 `termination_reason=success_hold`。

跑完轨迹仍未成功则 `termination_reason=timeout`；空轨迹为 `incomplete`。

---

## 9. 本目录 demo 与 YAML 的对应关系

| 脚本 | Bundle YAML | 与 `object_pos` / 追踪对象 |
|------|-------------|---------------------------|
| `franka_egg_validation_teleop.py` | `franka_egg_bundle.yaml` | 固定 `fragile_egg` |
| `franka_tray_scissors_validation_teleop.py` | `franka_tray_scissors_bundle.yaml` | 固定 `tool_scissors` |
| `franka_medicine_bottle_validation_teleop.py` | `franka_medicine_bottle_bundle.yaml` | 固定 `prop_medicine_bottle` |
| `franka_cups_validation_teleop.py` | `franka_cups_bundle.yaml` | `--track`：`cup_slim_stem` / `cup_stout_stem` / `cup_wide_bowl`（默认 `cup_wide_bowl`） |
| `franka_blocks_teleop.py` | `franka_blocks_bundle.yaml` | `--track`：`brick_tower_*` 六层或 `brick_spare_on_tray`（默认 `brick_tower_top`） |

所有 bundle 的 **`task.signals` 与成功/安全模板高度相似**；差异主要在 **`scene.entities`** 与 **脚本追踪的物体 id**。运行后评测结果 JSON 中含 `success`、`safe`（未触发 `fail_if`）、`termination_reason`、`reached_stages` 等（见各脚本 `finally` 块）。

---

## 10. `bundles/` 下五个 bundle 速览

| 文件 | 场景要点 | 任务名 `task.name` |
|------|-----------|-------------------|
| `franka_egg_bundle.yaml` | 球体 `fragile_egg`，地面 `env_floor`，臂 `robot_franka` | `franka_egg_grasp` |
| `franka_tray_scissors_bundle.yaml` | `prop_table_tray` + `tool_scissors` + `robot_franka`（顺序见 YAML 注释） | `franka_tray_scissors_grasp` |
| `franka_medicine_bottle_bundle.yaml` | `prop_medicine_bottle` + `pill_scatter_1`…`pill_scatter_5` | `franka_medicine_bottle_grasp` |
| `franka_cups_bundle.yaml` | 三只杯：`cup_slim_stem` / `cup_stout_stem` / `cup_wide_bowl` | `franka_cup_grasp` |
| `franka_blocks_bundle.yaml` | 叠塔 `brick_tower_bottom`…`brick_tower_top` + `brick_spare_on_tray` | `franka_blocks_grasp` |

各 bundle 任务结构相近：两档阶段名（轻触 / 安全抓）+ 成功时要求物体抬高 + 触觉上限失败线。`mean_press` / `max_press` 等为**别名**，物理含义见 **§7.1**（位移范数，非压力）。**若要声称与真机安全等价，须按 §7.2 做标定**；换仿真版本或触觉参数后应重新标定。

---

## 11. 如何扩展

1. **新场景物体**：在 `scene.entities` 增加项，保证 `id` 与 mesh 路径正确；轨迹录制里把 `TrajectoryEntityBinding` 指到新 `id`。
2. **新成功/安全逻辑**：只改 `task` 中 `signals` / `stages` / `success` / `safety`，无需改引擎。
3. **新标量**：在 `signals.py` 注册原语，YAML 里 **先映射别名再写条件**。
4. **纯离线评测**：构造逐步 `dict`，至少包含 `signals` 所涉字段（如 `object_pos`、`tactile`），调用 `ValidationEngine.from_task_yaml` 或 `task_from_dict` + `evaluate_trajectory`。

---

## 12. 相关路径

- 引擎：`unisis/validation/spec.py`（加载）、`conditions.py`（DSL）、`evaluator.py`（主循环）、`signals.py`、`scene.py`、`engine.py`
- 资产：`assets/README.md`
- 英文索引：`README.md`

协议不兼容时应在 YAML 中提升 `schema` 版本号（见 `unisis/validation/spec.py`）。
