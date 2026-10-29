<h1 align="center">Unisis</h1>

<p align="center"><strong>给 Agent 一个能动手的世界。</strong></p>

<p align="center">
搭好场景，让机器人行动，记录每一次交互。<br>
连接机器人任务、可视化反馈与学习数据的仿真工作空间。
</p>

<p align="center">
<a href="README.md">English</a> · 简体中文<br>
<a href="#快速开始">立即上手</a> ·
<a href="examples/README.md">探索示例</a> ·
<a href="docs/workflows/README.md">运行实验</a>
</p>

---

## “把汤罐头放进篮子。”

让 Agent 理解指令之后，再给它一个可以实际执行、观察和验证的环境。

![UnisisRender 实验室场景：Franka 机械臂伸向汤罐头，旁边放着篮子](docs/media/unisis-render-scene.webp)

<p align="center"><sub>UnisisRender 中的 Franka 操作场景 · 仿真环境 · 静态截图</sub></p>

**说出目标。** pi 编程 Agent 读取场景，选择已有操作原语，生成 Python 任务代码。

**交给物理仿真执行。** Unisis 在 Genesis 中运行抓取、抬升和放置动作，
任务脚本检查罐头最终是否进入篮子。

**看见动作的结果。** UnisisRender 展示同步的场景。需要采集数据时，
Unisis 还可以通过 LeRobot API 录制观测与动作。

[查看生成的任务 →](docs/media/readme_demo/agent_task.py) ·
[查看场景 →](examples/lab/franka_0_alphabet_soup_basket.yaml) ·
[复现演示环境 →](docs/media/readme_demo/README.md)

<details>
<summary>Agent 在这里做了什么？</summary>

这个示例中，pi 生成调用已有操作原语的 Python 代码，由 Unisis 执行；
模型并不在每个物理步推理动作。你也可以直接编写任务脚本。
上图展示渲染器画面，完整动作录屏尚未发布。

</details>

## 一个场景，不止一种实验方式

### 搭建你真正关心的任务

从几个刚体到机器人工作台，组合抓取、放置与堆叠任务，
再用 Python、键盘、相机或 Agent 驱动它们。
Genesis 和 Newton 提供物理后端，各示例会列出对应的运行条件。

[场景与机器人示例](examples/README.md) ·
[操作原语与任务合成](examples/synthesis/README.md) ·
[遥操作](examples/teleop/README.md)

### 看见世界如何响应

在 UnisisRender 中查看运行中的场景，或通过场景相机采集 RGB 与深度。
观察机器人的运动、物体接触和最终状态，让任务调试有据可查。

[Unity 渲染与相机](docs/rendering.md)

### 把交互变成数据，把数据带入实验

通过 LeRobot 直接录制观测与动作。需要策略实验时，
使用独立的原生 LIBERO 工作流，在隔离运行环境中进行评估、轨迹采集和
SmolVLA checkpoint 微调。

[数据集录制](docs/getting-started.md#data-recording) ·
[策略评估与微调](docs/workflows/README.md)

---

## 快速开始

**先跑通五个方块。无需机器人资源、模型权重或 Unity 应用。**

### 让编程 Agent 帮你安装

复制下面的完整提示词，让 Agent 检查机器、选择所需依赖并验证安装。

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

### 或者，自己运行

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

## 下一步，试试什么？

- [示例索引](examples/README.md)：任务分类、入口与运行条件。
- [覆盖验证与已知限制](examples/VALIDATION.md)：实际执行过的检查，包括引擎验证。
- [渲染指南](docs/rendering.md)：Unity 连接、Newton 相机与网格材质。
- [开发说明](docs/development.md)：格式化与协议代码生成。

涉及机器人模型、学习策略或硬件的示例，需要准备各入口列出的资源。
Unity 渲染需要单独的渲染器应用；Newton 暂不支持挂载在实体上的相机。
