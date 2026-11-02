# Synthesis Demo 说明

本目录包含操作原语的展示脚本。以下命令均从仓库根目录运行：

```bash
uv run python examples/synthesis/demo/<脚本名>.py [参数]
```

也可以使用交互式启动脚本，依次选择操作 demo 和该 demo 支持的场景：

```bash
examples/synthesis/demo/run.sh
examples/synthesis/demo/run.sh --vis --port 9000
```

启动脚本可从任意工作目录调用。`--vis`、`--port` 等参数会原样传递给选中的 Python 脚本，场景则由交互菜单通过 `--scene-yaml` 传入。测试脚本不在其可启动列表中。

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

### `load_demo_scene_yaml.py`

加载 lab3 bundle 或 `examples/lab` 场景，使用 Franka/Rizon4 将红、绿、蓝物体依次堆叠到黄色物体上，同时向 Unity 发布机器人遥测数据。

```bash
uv run python examples/synthesis/demo/load_demo_scene_yaml.py --scene-yaml franka_0_cube.yaml
```

默认场景为 `franka_0_cylinder.yaml`，文件名依次从 lab3 bundle 和 `examples/lab` 查找。

专有参数：

- `--idle`：只运行物理与 Unity 同步，不执行堆叠任务，适合测试 Unity 中的拖拽交互。

### `franka_screw_to_nut_contact_demo.py`

演示 Franka 将螺钉插入螺母、施加扭矩和使用夹爪旋拧的流程。

```bash
uv run python examples/synthesis/demo/franka_screw_to_nut_contact_demo.py
```

默认场景为 `franka_bolt_nut.yaml`，文件名从 `examples/synthesis/scene_yaml` 查找。使用 `-v` 或 `--vis` 显示 Genesis viewer。

> 已知问题：使用 `examples/lab/franka_bolt_nut.yaml` 实验室桌面场景时，首次插入并释放夹爪后，螺钉可能从螺母上倾倒，接触稳定性尚待处理。

### `PCB_to_holder_demo.py`

加载双 Franka、PCB 板和 PCB 板架场景。PCB 板堆放在两台机械臂之间，并由中央方块架空；demo 使用 `franka2` 抓取最上层 `PCB_2` 的近侧边缘，再沿世界坐标负 Y 方向向外拖动一小段距离。动作完成后持续运行物理与 Unity 同步。

```bash
uv run python examples/synthesis/demo/PCB_to_holder_demo.py
```

默认场景为 `assets/pcb/PCB/scene.yaml`。

### `PCB_cylinder_to_random_hole_demo.py`

Franka 抓取 `Cylinder_0` 并插入 PCB 板的随机孔位，默认场景为
`assets/pcb/Board/scene.yaml`。`--episodes` 限制轮数，省略时持续循环；
`--seed` 固定随机孔位选择。

```bash
uv run python -m examples.synthesis.demo.PCB_cylinder_to_random_hole_demo --episodes 1 --seed 0
```
