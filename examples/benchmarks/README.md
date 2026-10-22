# Unisis仿真验收测试用例

以下指令均在仓库根目录运行。用例通过 Unisis 调用 Genesis 后端；`--vis` 打开可视化窗口，去掉该参数可无头运行。普通场景可用 `--steps` 调整步数，用 `--cpu` 替换 `--gpu` 切换到 CPU。

PBD、MPM、刚体和流体用例使用 32 位精度，可在支持的 Metal 或 CUDA GPU 上运行。本文 FEM 用例使用隐式 FEM 与 SAP 接触求解，需要 64 位精度，Mac 上请使用 CPU；其 GPU 模式需要 CUDA。

## 刚体仿真用例

### 用例1：刚体自由落体

启动指令：`uv run python examples/benchmarks/rigid_free_fall.py --vis --gpu`

9 个刚性方块从不同位置和高度落向地面，默认运行 400 步。观察方块在重力下的运动、落地碰撞及最终停稳状态，体现刚体动力学、碰撞检测和地面接触求解能力。

### 用例2：刚体堆叠

启动指令：`uv run python examples/benchmarks/rigid_stack.py --vis --gpu`

5 个刚性方块沿竖直方向堆叠，在重力作用下相互接触并支撑，默认运行 600 步。观察堆叠结构是否保持合理高度、是否出现明显穿透或持续抖动，体现多个刚体之间的接触求解和堆叠稳定性。

### 用例3：Franka 推动方块

启动指令：`uv run python examples/benchmarks/rigid_franka_push.py --vis --gpu`

Franka 机械臂使用闭合夹爪，沿固定高度的路径推动地面上的方块，默认运行 800 步。观察手指与方块接触后能否推动方块，同时检查机器人活动连杆是否触地，体现关节控制、逆运动学和机器人与刚体之间的接触交互能力。

## 触觉传感器用例

三个独立脚本分别自动夹取木块、圆球和圆柱，直接运行即可打开机械臂抓取画面及左右指尖触觉位移图，无需选择物体或手动控制夹爪：

```bash
uv run python examples/benchmarks/tactile_grasp_cube.py --gpu --viewer
uv run python examples/benchmarks/tactile_grasp_sphere.py --gpu --viewer
uv run python examples/benchmarks/tactile_grasp_cylinder.py --gpu --viewer
```

每个脚本只包含一个待夹取物体，自动完成悬停、下降、夹紧、提起和保持，默认使用 GPU 并运行 400 步。可加 `--cpu` 使用 CPU、`--headless` 关闭窗口、`--steps` 调整运行长度；也支持显式指定 `--gpu --viewer`（`--vis` 与 `--viewer` 等效）。触觉图保持原例的 8×8 弹性体位移显示，读数未经标定。三个脚本各自包含完整场景代码，可独立运行。

原综合示例仍可运行：

启动指令：`uv run python examples/benchmarks/tactile_franka.py --vis --gpu`

Franka 两个指尖各安装 8×8 触觉阵列，自动完成悬停、下降、夹紧、提起和保持，默认运行 400 步（4 秒仿真时间）。窗口模式同样自动抓取，无需键盘操作；同时显示左右指尖触觉位移图。去掉 `--vis` 可无头运行，用 `--cpu` 替换 `--gpu` 可切换到 CPU。

默认抓取方块，`--object sphere` 改为抓球；`--sensor elastomer`（默认）读取弹性体标记位移，`--sensor depth` 读取接触深度，并沿探针法向转换为位移向量用于显示。读数未经标定，适合观察相对变化。终端输出抓取阶段、左右触觉峰值和最终抬升高度；`lifted` 和 `touch_detected` 是观测结果，不会强制判定短步数运行失败。`--steps` 只改变运行长度，完整动作在第 250 步进入保持阶段。该用例不启用 Unity 同步。

### 六维力曲线

三个独立脚本自动夹取木块、圆球和圆柱，同时显示机械臂画面及六维力曲线：

```bash
uv run python examples/benchmarks/tactile_wrench_cube.py --gpu --viewer
uv run python examples/benchmarks/tactile_wrench_sphere.py --gpu --viewer
uv run python examples/benchmarks/tactile_wrench_cylinder.py --gpu --viewer
```

曲线包含 Fx、Fy、Fz（N）和 Mx、My、Mz（N·m），每个分量分别显示左右指尖的读数，横轴为仿真时间。数据来自指尖与目标物体的真实仿真接触力；力矩按接触点到触觉面中心的力臂计算，两者均在各自指尖局部坐标系中表示，不由形变位移换算。力矩参考点与形变图示例的触觉阵列中心一致。对称夹取时部分分量接近零属于正常现象。

默认使用 GPU，自动完成 400 步夹取动作，结束后曲线窗口保留，便于截图；关闭曲线窗口即可退出。支持 `--cpu`、`--headless`、`--steps`，`--vis` 与 `--viewer` 等效。

## 柔性体仿真用例

### 用例1：PBD 软方块落地

启动指令：`uv run python examples/benchmarks/soft_pbd_drop.py --vis --gpu`

软方块在重力作用下落向地面，使用 PBD 求解，默认运行 180 步。观察落地时的形变及后续运动，体现基于粒子和约束的柔性体动力学、形状约束与地面接触能力。

### 用例2：PBD 软方块受压

启动指令：`uv run python examples/benchmarks/soft_pbd_press.py --vis --gpu`

固定软方块的底层粒子，由刚性压板下压、停留后抬起，默认运行 180 步。观察方块受压变形和释放后的恢复，体现 PBD 柔性体约束、局部固定以及刚体与柔性体的接触耦合能力。

### 用例3：PBD 软球碰撞

启动指令：`uv run python examples/benchmarks/soft_pbd_collision.py --vis --gpu`

两个软球从地板上方相向运动，在零重力下碰撞，默认运行 180 步。观察碰撞过程中的形变和运动变化，体现 PBD 柔性体之间的碰撞响应及约束求解能力。

### 用例4：FEM 软方块落地

启动指令：`uv run python examples/benchmarks/soft_fem_drop.py --vis --cpu`

四面体离散的弹性方块在重力作用下落向地面，使用隐式 FEM 与 SAP 接触求解，默认运行 180 步。观察碰撞时的弹性形变和后续状态，体现有限元弹性动力学与地面接触能力。

### 用例5：FEM 软方块受压

启动指令：`uv run python examples/benchmarks/soft_fem_press.py --vis --cpu`

固定软方块底部顶点，由带阻尼的位置控制驱动刚性压板平滑下压、停留和抬起，默认运行 180 步。观察压缩形变、释放后的恢复和压板稳定性，体现有限元边界约束、弹性响应以及刚体与 FEM 的接触耦合能力。

### 用例6：FEM 软球碰撞

启动指令：`uv run python examples/benchmarks/soft_fem_collision.py --vis --cpu`

两个四面体弹性球在零重力下相向运动，通过 SAP 处理软体间接触，默认运行 180 步。观察接触形变和碰撞后的运动，体现 FEM 柔性体之间的接触求解与弹性碰撞响应能力。

### 用例7：MPM 软方块落地

启动指令：`uv run python examples/benchmarks/soft_mpm_drop.py --vis --gpu`

弹性方块由材料粒子表示，在重力作用下落地，默认运行 180 步。粒子通过背景网格更新运动和形变，体现 MPM 弹性材料动力学、粒子与网格之间的信息传递及地面边界处理能力。

### 用例8：MPM 软圆柱受压

启动指令：`uv run python examples/benchmarks/soft_mpm_press.py --vis --gpu`

半径 6 cm、长度 12 cm 的软圆柱横放在地面上并固定底层粒子，由长宽 9 cm、厚 2 cm 的刚性压板从圆柱侧面偏心下压后释放，默认运行 180 步。压板使用带阻尼的位置和姿态控制保持水平；MPM 网格密度为 80 单元/m，每步使用 80 个子步。材料杨氏模量为 10,000 Pa。观察圆柱的局部压缩、横向形变和恢复过程，体现 MPM 弹性形变、局部固定以及刚体与材料粒子的耦合能力。脚本输出压板倾角、跟踪误差及受压区域下移量，并检查压板是否明显倾斜、完整演示是否产生至少 5 mm 的局部下移。

### 用例9：MPM 软球碰撞

启动指令：`uv run python examples/benchmarks/soft_mpm_collision.py --vis --gpu`

两个半径 8 cm 的软球从球心高度 9 cm 处相向运动，并受到向下重力，默认运行 180 步。软球通过共享背景网格交换动量，观察碰撞和地面附近的形变过程，体现 MPM 多个材料体之间的动量交换与弹性响应能力；接触效果受网格分辨率影响。

柔性体用例可用 `--resolution` 调整离散规模。不同求解器的参数含义和离散方式不同，这些用例用于观察各自的仿真能力，不能直接视为相同精度下的性能对比。

## 流体仿真用例

三个流体用例使用 SPH 粒子和 DFSPH 压力求解器，默认运行 500 步，可用 `--particle-size` 调整粒子间距。容器侧面和底面同时设置 SPH 盒边界，以限制粒子越界；本组用例不用于验收开放边缘的溢流行为。

### 用例1：水块落入容器

启动指令：`uv run python examples/benchmarks/fluid_drop.py --vis --gpu`

一块初始水体在重力作用下落入容器，随后铺开并逐渐趋于静止，容器侧壁高度为 30 cm。观察自由液面变化、流体运动及容器内的粒子分布，体现流体重力响应、压力求解和容器边界处理能力。

### 用例2：溃坝流动

启动指令：`uv run python examples/benchmarks/fluid_dam_break.py --vis --gpu`

水体初始集中在容器一侧，释放后在重力作用下向另一侧铺展，容器侧壁高度为 30 cm。观察水体前沿推进、碰壁和后续液面变化，体现非静态自由液面流动、压力响应及边界接触能力。

### 用例3：刚性球落水

启动指令：`uv run python examples/benchmarks/fluid_ball_drop.py --vis --gpu`

刚性球从水体上方落下，与容器中的水发生相互作用，容器侧壁高度为 30 cm。观察球的下落、水体受扰动后的运动及球的后续状态，体现刚体与流体之间的双向耦合能力。

## GPU并行计算性能测试用例

### 用例1：Franka 多环境并行仿真

启动指令：`uv run python examples/benchmarks/performance_parallel.py -B 30000`

参考 Genesis 官方 Franka 性能场景，在 GPU 上并行构建 30000 个环境，每个环境包含地面和 Panda 机械臂，并持续施加固定关节位置目标。使用 32 位精度和性能模式，关闭可视化，体现多个独立环境的 GPU 批量并行推进能力。

脚本先执行一步编译，再预热 45 秒、计时 15 秒。计时包含 Unisis 每步推进开销，不包含初始化、场景构建、首次步进编译和预热。输出每环境 FPS、总 FPS 和实时倍率，并将结果保存至 `output/benchmarks/`。

可用 `-B` 调整并行环境数量，`--warmup` 和 `--duration` 调整计时窗口。性能验收应记录 GPU 型号、依赖版本和环境数量，并在相同配置下比较结果；30000 环境的指令是测试负载配置，不代表本机已完成该规模的性能验收。

## 触觉传感器仿真性能测试用例

启动指令：`uv run python examples/benchmarks/performance_tactile.py -B 20`

`-B` 指定并行环境数量，默认 20。每个环境包含一个自动夹取木块的 Franka，两个指尖各安装 8×8 弹性体触觉阵列。默认使用 GPU 无头运行并开启性能模式（`performance_mode=True`），先执行 300 步完成抓取和首次编译，再预热 5 秒、计时 15 秒。每个批量帧均推进所有环境，并读取所有环境的左右触觉数据。

触觉频率 `tactile_hz = 1 / dt`，当前 `dt=0.002`，即 500 Hz，不随并行环境数量变化。输出沿用 Franka 性能测试的基础字段，`steps` 为计时期间完成的批量帧数；最后的 `total_fps = steps / elapsed_seconds × B`，表示按实际耗时计算的所有环境合计 FPS，包含仿真推进、触觉数据传回 CPU 和有效性检查。结果同步保存至 `output/benchmarks/tactile_<时间戳>.json`。

支持 `-B` / `--n-envs`、`--cpu`、`--gpu`、`--warmup`、`--duration` 和 `--output-dir`。

## 场景加载与解析性能测试用例

默认场景文件为同目录下的 `performance_scene_franka_cube.yaml`，包含一个地面、一个 Franka 和 4998 个随机大小、颜色的方块、球体及圆柱，共 5000 个实体，带随机位置扰动并留出物体间距。使用固定随机种子 42，通过 `uv run --no-sync python` 调用 PyYAML 的 `safe_dump` 批量生成。每个物体都显式写出配置，未使用 YAML 锚点或运行时复制。以下三个模式各计时一次：

```bash
uv run python examples/benchmarks/performance_scene_load_parse.py --load
uv run python examples/benchmarks/performance_scene_load_parse.py --parse
uv run python examples/benchmarks/performance_scene_load_parse.py --load_and_parse
```

`--load` 只测从磁盘读取 YAML 文本；`--parse` 提前读入文本，再测 YAML 解析、实体路径解析和场景配置转换；`--load_and_parse` 连续测量读取与解析的总耗时，也是未指定模式时的默认行为。解析复用 `load_scene_yaml.py` 所用的 `UnisisBaseEnv` 配置处理方法，在准备好配置后停止，不初始化 Genesis，不创建实体或构建场景，不读取 MJCF/网格模型内容。依赖导入和环境对象准备不计入耗时。

耗时字段位于输出末尾，单位均为秒：加载模式输出 `load_time`，解析模式输出 `parse_time`，加载＋解析模式依次输出 `load_time`、`parse_time`、`load_and_parse_time`；`passed_5_seconds` 表示该模式耗时不超过 5 秒。结果同时保存至 `output/benchmarks/scene_<模式>_<时间戳>.json`。可通过 `--scene-yaml` 指定其他场景，通过 `--output-dir` 指定结果目录。
