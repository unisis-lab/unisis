# Unisis

[English](README.md) · 简体中文

**搭建机器人场景、执行任务，把仿真过程变成训练数据。**

Unisis 将 Python 任务代码与 Genesis / Newton 物理仿真、可选的 Unity 渲染和
LeRobot 数据录制连接起来。独立的实验工作流支持原生 LIBERO 评估、策略轨迹采集和
SmolVLA 微调。

[快速开始](#快速开始) · [示例索引](examples/README.md) · [实验工作流](docs/workflows/README.md) · [渲染指南](docs/rendering.md)

![UnisisRender 渲染的仿真实验室：Franka 机械臂、食品物体与篮子](docs/media/unisis-render-scene.webp)

*UnisisRender 中的 Franka 操作场景，包含食品物体与篮子。这是仿真环境的静态截图。*

## 从任务到结果

![Python 任务代码交给 Unisis 执行物理仿真，输出渲染画面或录制数据](docs/media/task-flow.svg)

描述任务，自己编写或让编程 Agent 生成 Python 控制代码，再放到场景中执行。
Unisis 运行物理仿真，提供观测与动作接口，并可将场景同步到 UnisisRender，
或将过程录制成 LeRobot 数据集。

例如，[Agent 任务演示源码](docs/media/readme_demo/README.md)从
“把字母汤罐头放进篮子”出发：pi 编程 Agent 生成 Python 任务代码，
Unisis 执行抓取和放置原语，最后检查物体位置是否满足目标。
这里 Agent 负责生成控制代码，并非在每个物理步运行学习策略。

## 可以做什么？

| 任务 | 推荐入口 |
| --- | --- |
| 仿真刚体与机器人模型 | [基础示例](examples/basic/)和[机器人索引](examples/README.md) |
| 构建抓取、放置与堆叠任务 | [操作任务与数据合成](examples/synthesis/README.md) |
| 通过键盘、相机或 Agent 控制机器人 | [遥操作](examples/teleop/README.md) |
| 录制用于学习的观测与动作 | [LeRobot 数据录制](docs/getting-started.md#data-recording) |
| 评估策略、采集轨迹和微调 checkpoint | [实验工作流](docs/workflows/README.md) |
| 在 Unity 中查看场景或采集 RGB / 深度 | [渲染与相机](docs/rendering.md) |

## 用 AI Agent 安装

<details>
<summary>展开完整安装提示词，复制到你的编程 Agent 中</summary>

在准备运行 Unisis 的环境中使用下面的提示词。Agent 会检查环境，只询问尚未明确的
使用目标或引擎偏好，并按你的选择安装依赖。

```text
请在当前环境中安装并验证 Unisis，实际执行安装，而不只是提供说明。
仓库：https://github.com/unisis-lab/unisis

1. 如果当前目录已是这个仓库，复用它并保留本地改动；否则克隆到合适的新目录，
   使用我指定的版本或默认分支。先阅读该版本的 README 和依赖清单。
   涉及学习工作流时，还要阅读 .agents/skills/unisis-workflows/SKILL.md
   和 docs/workflows/README.md。遵循当前检出版本的说明。
2. 自行检查操作系统、架构、Python/uv、可用 GPU 与驱动、已有环境和已安装依赖。
   不要让我重复提供本地可以查到的信息。环境发现阶段不要安装软件包。
3. 优先采用我已经说明的用途和引擎偏好。如果缺失，询问我要做什么，例如
   仿真/渲染、数据采集、策略推理、训练/评估或仅使用 CLI；有必要时再询问引擎。
   如果我不确定，根据机器和目标推荐合适选项。只询问未明确的问题，并在收到
   回答后再安装。LIBERO 是基于原生 MuJoCo 的基准，不是可互换的仿真引擎；
   不要默认我要使用 LIBERO 或 SmolVLA。
4. 解释满足目标所需的最小受支持依赖组合，然后安装。不要默认安装全部 extras
   或全部工作流 profiles。检查实际依赖边界；如果所选引擎依赖更大的共享包组，
   说明这个限制，在超出我选择的范围之前先询问。
   仅使用 CLI 时保留根目录 .venv，并在仓库根目录运行：
   UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups
   工作流仅安装当前操作需要的 profiles：
   uv sync --locked --project profiles/<profile>
   不要将 CLI 的 UV_PROJECT_ENVIRONMENT 覆盖值带入 profile 命令，
   不要合并各 profile 的虚拟环境。根目录 uv sync 包含 simulation 依赖组，
   仅在符合我的选择时使用。保留锁文件和已有环境，不要悄悄换成另一套依赖组合。
5. 只验证所选功能，从低成本检查开始。CLI 检查包括
   .venv-workflows/bin/unisis --help、capabilities、相关 schema 和示例配置。
   对已安装的原生 LIBERO runtime，按指南执行 reset/render/step 检查
   （macOS 使用 MUJOCO_GL=glfw）；其他引擎运行其文档中的最小冒烟检查。
   安装成功不等于渲染、模型或端到端工作流已经可用。
   除非所选任务需要且已获授权，不要下载模型权重或启动训练。
6. 按需使用可写缓存，不要删除已有缓存。复用现有认证，不要索取或打印密钥。
   如有平台、权限或依赖阻碍，报告具体原因，不要修改锁文件绕过问题。
   最后报告安装路径、实际执行的检查与结果、尚未验证的部分，
   以及针对我所选目标的下一条命令。
```

</details>

## 快速开始

需要 Python **3.12+** 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。
在仓库根目录运行：

```bash
git clone https://github.com/unisis-lab/unisis.git
cd unisis
uv sync

# CPU 上运行 Genesis，显示五个彩色方块，无需 Unity 客户端。
uv run python -m examples.basic.stack_cubes_gnp -b g --cpu --no-client --steps 300 -v
```

后端可视化窗口会打开，方块在重力作用下落定。去掉 `-v` 可进行无窗口冒烟检查。
这个基础场景无需机器人资源或模型权重；首次运行可能需要等待后端初始化。

`uv sync` 包含仿真依赖和 LeRobot 录制工具。如需 Newton，使用
`uv sync --extra newton` 安装，并将示例参数改为 `-b n`。
其他用途请参考[安装选项与资源准备](docs/getting-started.md)。

### 录制第一个数据集

```bash
uv run python -m examples.basic.record_lerobot_g --cpu --frames 60
```

该示例无需窗口，通过官方 LeRobot API 将小型基础场景录制到
`outputs/test/LerobotDataset`。下一步见[录制与可视化](docs/getting-started.md#data-recording)。

### 使用实验 CLI

运行评估、轨迹采集或微调时，先创建独立的轻量 CLI 环境，
再按实验需要安装对应的运行时 profiles：

```bash
UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups
.venv-workflows/bin/unisis --help
```

profiles、策略进程、配置与数据约定见[工作流指南](docs/workflows/README.md)。
原生 LIBERO 使用独立运行时中的 MuJoCo，与 Genesis / Newton 场景示例分开。

## 继续探索

- [示例索引](examples/README.md)：任务分类、入口与运行条件。
- [覆盖验证与已知限制](examples/VALIDATION.md)：实际执行过的检查，包括引擎验证。
- [渲染指南](docs/rendering.md)：Unity 连接、Newton 相机与网格材质。
- [开发说明](docs/development.md)：格式化与协议代码生成。

涉及机器人模型、学习策略或硬件的示例，需要准备各入口列出的资源。
Unity 渲染需要单独的渲染器应用；Newton 暂不支持挂载在实体上的相机。
