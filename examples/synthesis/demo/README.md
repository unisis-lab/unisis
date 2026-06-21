# Synthesis Demo 说明

本目录包含操作原语、LIBERO 任务和 LLM Agent 的展示脚本。以下命令均从仓库根目录运行：

```bash
uv run python examples/synthesis/demo/<脚本名>.py [参数]
```

多数 demo 会在任务完成后重置场景并循环执行，使用 `Ctrl+C` 停止。启用 Unity 同步的脚本默认读取项目配置中的端口，也可以通过 `--port` 覆盖。

## 通用参数

除特别说明外，demo 均支持：

- `--scene-yaml`：场景文件名或完整路径。不同 demo 的默认场景和文件名查找目录见各自说明。
- `--port`：Unity 同步 TCP 端口；不指定时使用项目配置。
- `-v, --vis`：显示 Genesis viewer。

## Demo 列表

### `franka_alphabet_soup_basket_demo.py`

Franka 抓取 alphabet soup 罐头并放入篮子，循环展示固定的抓取和放置原语。

```bash
uv run python examples/synthesis/demo/franka_alphabet_soup_basket_demo.py
```

默认场景为 `franka_0_alphabet_soup_basket.yaml`，文件名从 `examples/lab` 查找。

### `franka_libero_object_basket_demo.py`

通用 LIBERO 篮子任务 demo。根据场景文件自动选择目标物体及对应的抓取、放置参数，支持 `examples/lab/libero` 中的罐头、酱料、牛奶、黄油等篮子场景。

```bash
uv run python examples/synthesis/demo/franka_libero_object_basket_demo.py --scene-yaml franka_ketchup_basket.yaml
```

默认场景为 `franka_alphabet_soup_basket.yaml`，文件名从 `examples/lab/libero` 或 `examples/lab` 查找。

专有参数：

- `--scene-offset X Y Z`：覆盖 YAML 中的 Unity 可视场景偏移，不改变物理后端坐标。

### `franka_black_bowl_bottom_drawer_demo.py`

Franka 将黑碗放入白色柜子的底层抽屉，然后关闭抽屉，完成后重置并循环展示。

```bash
uv run python examples/synthesis/demo/franka_black_bowl_bottom_drawer_demo.py
```

默认场景为 `franka_black_bowl_bottom_drawer.yaml`，文件名从 `examples/lab/libero` 查找。

### `franka_yellow_white_mug_microwave_demo.py`

Franka 将黄白杯放入微波炉并关闭炉门，完成后重置并循环展示。

```bash
uv run python examples/synthesis/demo/franka_yellow_white_mug_microwave_demo.py
```

默认场景为 `franka_yellow_white_mug_microwave.yaml`，文件名从 `examples/lab/libero` 查找。

### `franka_agent_basket_demo.py`

由 LLM Agent 根据自然语言任务选择场景物体、规划操作原语、执行检查与失败重试，并输出中文实验报告。运行前需要配置 `unisis/ai.yaml` 或 `UNISIS_LLM_*` 环境变量。

```bash
uv run python examples/synthesis/demo/franka_agent_basket_demo.py --cpu --task "pick up the ketchup and place it in the basket" --scene-yaml franka_ketchup_basket.yaml
```

参数：

- `--task`：自然语言任务，默认抓取 ketchup 并放入篮子。
- `--min-agent-successes`：进入固定计划验证前要求的 Agent 成功次数，默认 `3`。
- `--validation-runs`：固定计划验证次数，默认 `3`，设为 `0` 可跳过。
- `--max-attempts`：单步骤最大重试次数，默认 `3`。
- `--cpu`：使用 CPU；不指定时使用 GPU。

默认场景为 `franka_ketchup_basket.yaml`，文件名从 `examples/lab/libero` 或 `examples/lab` 查找。

### `load_demo_scene_yaml.py`

加载 lab3 bundle 或 `examples/lab` 场景，使用 Franka/Rizon4 将红、绿、蓝物体依次堆叠到黄色物体上，同时向 Unity 发布机器人遥测数据。

```bash
uv run python examples/synthesis/demo/load_demo_scene_yaml.py --scene-yaml franka_0_cube.yaml
```

默认场景为 `franka_0_cylinder.yaml`，文件名依次从 lab3 bundle 和 `examples/lab` 查找。

专有参数：

- `--idle`：只运行物理与 Unity 同步，不执行堆叠任务，适合测试 Unity 中的拖拽交互。

### `screw_to_nut_contact_demo.py`

演示螺钉插入螺母、施加扭矩和夹爪旋拧流程，使用 Genesis CPU 后端并固定显示 viewer。

```bash
uv run python examples/synthesis/demo/screw_to_nut_contact_demo.py --scene-yaml franka_bolt_nut.yaml
```

该脚本不支持 `--port` 和 `--vis`，会固定显示 Genesis viewer。

- `--scene-yaml`：场景文件名或完整路径，默认 `franka_bolt_nut.yaml`，文件名从 `examples/synthesis/scene_yaml` 查找。

## 测试脚本

- `franka_alphabet_soup_basket_demo_test.py`：循环执行 alphabet soup 篮子任务，统计成功率并保存成功或失败录像。
- `load_demo_scene_yaml_test.py`：堆叠任务的结果检查与失败录像脚本。

这两个文件用于调试和验证，不是常规展示入口；生成内容会写入 `output/`。
