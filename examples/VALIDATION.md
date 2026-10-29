# Examples 整理与覆盖验证

2026-10-29，本轮目标是让入口、依赖、资源和运行条件清楚可辨。
目录迁移见 [索引](README.md#路径迁移)。以下区分静态检查、命令启动、
真实引擎运行和完整任务成功；不同层级不能互相替代。

## 环境与全量检查

- macOS / Apple M3 Pro，Python 3.12，Genesis 1.4.3、Newton 1.6.0、MuJoCo 3.12.0。
- 使用隔离环境安装当前 lock 的默认依赖、`newton` / `dev` extra；Go2 CLI 另安装 `rsl-rl-lib==2.2.4`。
- `assets` 子模块完整初始化到仓库固定的 `49c28ced49efaeade2c836a9f601c2971cc3a849`，包括 LFS 文件。
- 351 个 Python 文件均可解析：302 个 CLI 的 `--help` 全部通过，44 个支持模块，5 个不提供 CLI 的入口。
  后五个是四个抓取诊断器与 `execute_joint_path_demo`，没有用 `--help` 冒充执行验证。
- 173 份场景 YAML、6,392 个实体：按加载器规则检查直接模型引用、预设和位置配置，未发现缺失。
  这不包含每个模型的所有嵌套纹理/网格、所有引擎兼容性或任务成功率。
- 130 个 LIBERO 场景的目标与对应 BDDL 核对；迁移回归另覆盖布局与动作计划。
- 四个 LIBERO shell 启动器语法、列表和 28 个场景别名解析通过；没有启动摄像头或外部追踪器。
- 777 项 pytest 可正常收集；选定回归 **318 passed / 3 skipped / 15 deselected**。
  3 项跳过需要 MediaPipe 手模型；15 项未选包括长期入篮实验和工作流集成测试。
- 修改的 Python 文件通过 Ruff；examples 文档中的相对链接检查通过。

## 真实运行的覆盖

| 类别 | 执行内容 | 结果与边界 |
| --- | --- | --- |
| 基础刚体 | Genesis 自由落体 60 步；Genesis / Newton 堆叠各 20 步 | 通过；检查状态，不代表长时间稳定性 |
| 录制 | LeRobot 8 帧、SO101 MPM 接触录像 3 帧、Genesis 方块录像 100 帧 | 通过；生成数据集与 MP4，录像可解码 |
| 原生软体 / 接触 | MPM drop GPU 5 步；FEM 接触 CPU 0.2 秒；螺母螺栓 CPU 5 步 | 通过；FEM 生成 4 帧视频，Metal 不支持其 float64 GPU 模式 |
| 流体 / 触觉 | fluid drop GPU 5 步，粒径 0.04；tactile Franka CPU 3 步 | 通过；不是所有触觉可视化入口的实际运行 |
| 操作原语 | `synthesis.primitives.control.execute_joint_path_demo` | 完整入口运行退出正常 |
| LIBERO 合成场景 | spatial / object / goal / 10 / 90 各一场，Genesis 加载后各推进 20 步 | 全部通过、位姿有限；未执行全部 130 项操作任务 |
| 遥操作 | Agentic 场景加载与短步进；native MuJoCo cube 场景 20 步；14 个 AnyTeleop wrapper 从仓库外运行 `--help` | 通过；输入映射另有回归测试，实时硬件未测 |
| 策略 | H1 checkpoint 合成观测前向 30 步；异步客户端 mock smoke | 通过；不是完整行走或 SmolVLA 模型评估 |
| 论文工具 | 静态场景 RGB / mask 同步录像；视频抽帧与透明 mask 工具 | 通过；静态录像短运行产生 1 组同步帧 |
| workflows | 配置、策略协议、运行入口等回归测试 | 通过；没有在原生 LIBERO 隔离环境跑模型评估或训练 |

五场 Genesis 样本分别是：

- spatial：`pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate`
- object：`pick_up_the_alphabet_soup_and_place_it_in_the_basket`
- goal：`open_the_middle_drawer_of_the_cabinet`
- 10：`KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it`
- 90：`KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet`

本地详细命令、退出码和日志在 `output/examples_validation/`，运行产物不提交。
`entrypoints.json`、`engines.json`、`scenes.json` 分别记录 CLI、物理 smoke 和场景 smoke。

## 本轮处理的失败

- AnyTeleop wrapper 的同名循环导入改为明确的 RealSense 基线模块路径，大小写目录迁移同步到调用者和测试。
- 原生 Genesis `ViewerOptions.max_FPS` 改为当前 `refresh_rate`；SO101 录像参数移到 `start_recording()`。
- Franka YAML 使用 `file_preset: franka`，删除 8 处缺少网格的局部 XML 副本；两个 native MuJoCo 构建器使用完整预设模型。
- 6 份 lab Franka 配置不再引用不存在的 `output/lab/robot`；无调用者且缺资源、含非法坐标的旧环境及孤立 glTF 移除。
- 删除依赖缺失 `assets/basic` 模型的三个入口、调用已移除触觉 API 的旧 IK 控制入口、使用失效 morph 参数的旧 auto-grasp ablation。
- 堆叠验证器改用现有 `resolve_stack_steps`；H1 检查在缺 checkpoint 时返回失败，避免输出误报成功。
- 删除已退役入口的孤立测试；修正仍有效测试的旧 API 预期。手模型测试用 `UNISIS_HAND_MODEL` 指定路径，缺模型明确 skip；BDDL 缺资源也明确 skip，不再空循环通过。

## 状态恢复修复与未覆盖项

后续修复已让 [backends 诊断](diagnostics/backends/README.md) 中两项通过
Genesis 1.4.3 CPU 实际运行，原断言保持有效：

1. `genesis_checkpoint_g`：通过 `Trajectory(path, scene=scene)` 原地恢复，
   保持已有实体与相机绑定，并读取文件中记录的物理步数。示例恢复到第 35 步，位置误差在 1e-4 内。
2. `genesis_backend_state_g`：整场无状态重置将 Unisis 步数归零；自定义快照恢复捕获的计数。

相关回归 `tests/test_backend_state.py` 与 `tests/test_reset_scene_pose.py`：
**10 passed**。覆盖位置恢复、控制力恢复、场景和实体身份保持、恢复后的下一步位置、
再次捕获的计数以及 `sync_step_count=False`。原始覆盖报告的 318 项结果属于此前整理批次。
新增日志为 `engine-checkpoint-fixed.log`、`engine-backend-state-fixed.log` 和
`backend-state-regression.log`，位于 `output/examples_validation/`。

这两项继续归于后端诊断，默认 checkpoint 扩展名改为 `.gstraj`。
checkpoint 恢复的计数取文件中各环境的最大物理步数；内存快照保存的是 Unisis 计数。
本次状态恢复修复未验证 GPU、并行环境或 Unity 客户端。

实时 webcam / RealSense / USB follower、Unity 客户端、外部追踪器、LLM、
完整策略训练/评估和长时间成功率未覆盖。完整堆叠测试启动后因超出本轮 smoke
范围中止，不计为通过；原生 LIBERO 的 260 项可选比较测试因独立依赖未安装而跳过，
也不计入上述通过数。

## 复跑常用检查

从仓库根目录运行；native LIBERO 请另按 `profiles/` 的工作流说明安装，勿混装。

```bash
git submodule update --init --depth 1 assets
uv sync --locked --extra newton --extra dev
uv run pytest -q tests/test_anyteleop_libero_entrypoints.py \
  tests/test_example_asset_resolution.py tests/test_libero_migration_scripts.py \
  tests/test_realsense* tests/test_lab_libero_object_basket.py \
  tests/test_replay_cube_dataset.py tests/workflows \
  -k 'not integration and not test_lab_libero_object_places_item_in_basket'
uv run python -m examples.basic.stack_cubes_gnp -b g --cpu --no-client --steps 20
uv run python -m examples.basic.stack_cubes_gnp -b n --cpu --no-client --steps 20
uv run python -m examples.basic.so101_soft_contact_g --cpu --headless --frames 3 \
  --output output/examples_validation/so101.mp4
uv run python -m examples.benchmarks.fluid_drop --gpu --steps 5 --particle-size 0.04
uv run python -m examples.policies.so101_purple_die_lerobot_async --smoke
```
