<h1 align="center">Unisis</h1>

<p align="center"><strong>机器人仿真、任务执行与数据采集。</strong></p>

<p align="center">
用 Python 或 YAML 配置场景，通过脚本或遥操作控制机器人，<br>
将相机图像和动作保存为 LeRobot 数据集。
</p>

<p align="center">
<a href="README.md">English</a> · 简体中文<br>
<a href="#让编程-agent-帮你安装">Agent 安装 Prompt</a> ·
<a href="#快速开始">立即上手</a> ·
<a href="examples/README.md">探索示例</a> ·
<a href="docs/workflows/README.md">运行实验</a>
</p>

---

## 看看 Unisis 能做什么

[![Unisis 能力总览：场景、机器人控制、任务执行、数据采集、可视化与策略工作流](docs/media/unisis-preview.gif)](docs/media/unisis-overview.mp4?raw=true)

[下载完整视频（60 秒）](docs/media/unisis-overview.mp4?raw=true) · [下载 Agent 操作快剪（20 秒）](docs/media/unisis-agent-dst.mp4?raw=true) · [素材与验证说明](docs/media/readme_demo/overview/README.md)

上方是 12 秒循环预览：Agent 生成脚本、机械臂抓取、多视角数据和渲染对比。
完整视频 60 秒，配有中文字幕。

## 功能与示例

任务可以自己写成 Python 脚本，也可以让编程 Agent 调用已有的抓取、放置函数。
遥操作支持键盘和相机输入。UnisisRender 负责显示同步场景。

| 能力 | 具体示例 | 可以看到或得到什么 |
| --- | --- | --- |
| **搭建场景** | [YAML 实验室场景](examples/lab/README.md)、[基础物理示例](examples/README.md) | 配置机器人、物体与相机，在 Genesis 或 Newton 中运行支持的场景 |
| **执行任务** | [抓取与放置](examples/synthesis/demo/README.md)、[Agent 生成的任务](docs/media/readme_demo/agent_task.py) | 可检查的 Python 操作流程，以及任务目标检查结果 |
| **遥操作机器人** | [Franka 键盘控制](examples/teleop/agentic/README.md)、[相机与体感输入](examples/teleop/README.md) | 控制末端位置、朝向和夹爪；不同输入方式按示例准备设备 |
| **采集与回放** | [LeRobot 录制入门](examples/basic/record_lerobot_g.py)、[任务录制与回放](examples/synthesis/README.md) | 保存相机观测和动作，检查录制的任务轨迹 |
| **运行策略实验** | [原生 LIBERO → 采集 → SmolVLA 微调 → 评估](docs/workflows/README.md) | 数据集、模型 checkpoint 与评估记录；需要对应运行环境及模型 |
| **观察与调试** | [UnisisRender 与场景相机](docs/rendering.md) | 同步渲染画面与 RGB / 深度观测 |

场景仿真使用 Genesis / Newton；原生 LIBERO 策略实验使用独立的 MuJoCo 运行时。
当前微调流程面向原生 LIBERO 数据，不代表任意自建场景都能直接接入训练。
各示例的运行条件及已验证范围见[示例索引](examples/README.md)与[覆盖验证](examples/VALIDATION.md)。

## “把汤罐头放进篮子。”

这个示例让 Franka 抓起桌上的汤罐头，放进旁边的篮子。

<p align="center"><sub>Genesis 与 UnisisRender 同屏对比 · 同一次仿真、同一机位 · 4 倍速 · 28 秒</sub></p>

[下载对比视频](docs/media/genesis-vs-unisisrender.mp4?raw=true) · [录制说明](docs/media/readme_demo/comparison.md)

编程 Agent 读取场景后生成 Python 脚本，调用已有的抓取、抬升和放置函数。
Unisis 在 Genesis 中执行脚本，最后检查罐头是否落在篮子内；UnisisRender 同步显示动作。
需要保存观测和动作时，可以接入 LeRobot 录制接口。

[查看生成的任务 →](docs/media/readme_demo/agent_task.py) ·
[查看场景 →](examples/lab/franka_0_alphabet_soup_basket.yaml) ·
[复现演示环境 →](docs/media/readme_demo/README.md)

<details>
<summary>Agent 在这里做了什么？</summary>

这个示例中，编程 Agent 生成调用已有操作原语的 Python 代码，由 Unisis 执行；
模型并不在每个物理步推理动作。你也可以直接编写任务脚本。
视频展示同一次仿真在两种渲染器中的效果，统一机位，两侧均以 4 倍速播放。

</details>

## 快速开始

**推荐让编程 Agent 完成安装与验证：复制下方完整 Prompt 即可开始。**

也可以按后面的手动步骤先跑通五个方块，无需机器人资源、模型权重或 Unity 应用。

### 让编程 Agent 帮你安装

复制下面的完整提示词，让 Agent 检查机器、选择所需依赖并验证安装。

<details open>
<summary>完整安装 Prompt（默认展开，可直接复制）</summary>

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
   场景需要资源时，从 https://github.com/unisis-lab/unisis-assets.git
   初始化 assets 子模块并保持主仓库固定的提交；更新前执行
   git submodule sync -- assets，并获取 Git LFS 实体文件。
   如果目标需要 Unity 渲染，先检查是否已安装 UnisisRenderApp；未安装时按
   docs/rendering.md 从 https://github.com/unisis-lab/unisis-render-app.git
   下载应用及 Git LFS 文件到 ../unisis-render-app，已有仓库则复用。
   connections.yaml 必须放在应用旁边，host/port 与后端一致。
   渲染器是独立的可选应用，不是子模块；当前预构建版本仅支持 macOS。
   仓库尚未公开或平台不支持时，报告具体阻碍。
5. 只验证所选功能，从低成本检查开始。CLI 检查包括
   .venv-workflows/bin/unisis --help、capabilities、相关 schema 和示例配置。
   对已安装的原生 LIBERO runtime，按指南执行 reset/render/step 检查
   （macOS 使用 MUJOCO_GL=glfw）；其他引擎运行其文档中的最小冒烟检查。
   安装成功不等于渲染、模型或端到端工作流已经可用。
   除非所选任务需要且已获授权，不要下载模型权重或启动训练。
   Unity 渲染还要启动应用，检查真实后端连接与场景同步，不能只检查下载成功。
6. 按需使用可写缓存，不要删除已有缓存。复用现有认证，不要索取或打印密钥。
   如有平台、权限或依赖阻碍，报告具体原因，不要修改锁文件绕过问题。
   最后报告安装路径、实际执行的检查与结果、尚未验证的部分，
   以及针对我所选目标的下一条命令。
```

</details>

### 手动安装并运行仿真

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

### 录制第一个数据集（可选）

```bash
uv run python -m examples.basic.record_lerobot_g --cpu --frames 60
```

该示例无需窗口，将 60 帧场景观测和示例动作写入
`outputs/test/LerobotDataset`。它用于验证录制链路，不包含机器人操作演示。
下一步见[录制与可视化](docs/getting-started.md#data-recording)。

### 只需要策略实验？

可以跳过上面的仿真安装。在仓库根目录创建独立的轻量 CLI 环境，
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
需要 Unity 渲染但尚未安装 **UnisisRenderApp** 时，统一从
[unisis-lab/unisis-render-app](https://github.com/unisis-lab/unisis-render-app)
下载，按[渲染指南](docs/rendering.md#unisisrender--unity)安装并连接。
它作为独立可选仓库放在 `../unisis-render-app`，不做子模块；当前预构建版本
支持 macOS，仓库计划公开。Newton 暂不支持挂载在实体上的相机。
