# dst Agent 操作快剪

[20 秒视频](../../unisis-agent-dst.mp4) · [Agent 生成的脚本](agent_scene.py) · [运行记录](provenance.json)

任务：用 Unisis 创建三个彩色方块和一个下落的球，运行仿真并录制 6 秒视频。

Agent 在 dst 0.18.0 中读取本仓库的场景示例和相机接口，编写 `scene.py`，执行脚本，
读取结果文件并抽帧检查。父进程提供任务要求、现有 Python 环境和单次运行授权；
没有替 Agent 编写或修改场景脚本。存档脚本与 Agent 生成文件的 SHA-256 一致。

最终输出为 960×720、30 FPS、180 帧、6 秒 H.264 视频。球从高处落下后停在绿色方块上；
逐帧位置记录、视频参数校验和物理检查均保存在原始 `result.json`。

## 录制与剪辑

终端画面来自 dst 实际运行的 PTY 字节流，使用 xterm/headless 解码 ANSI 后渲染字符。
不是桌面录屏，也没有手写对话、补造工具输出或模拟打字。标题是后期添加的。
20 秒版保留 14 秒终端快剪，接上 6 秒原速仿真；60 秒介绍片中终端压至 8 秒，
仿真仍保留 6 秒。剪辑时间点见本地 `output/dst-demo/edit.json`。

本机 dst 全局配置仍加载旧仓库的 Unisis 领域插件。首次尝试因此未执行任务；
成功录制使用独立的 `--patch` 启动配置，不加载这些旧插件，改用 dst 标准代码工具。
没有修改全局配置、认证或默认权限策略。此次验证的是“编程 Agent 调用 Unisis Python API”，
不是旧版 Unisis 插件的运行能力。

执行时首次命令因 Quadrants 缓存写入权限失败；同一命令获单次授权后成功。
录制到结果文件后，恢复同一个 dst 会话完成截图检查，没有重新运行仿真。
这些设置、等待和失败片段未纳入快剪，原始记录均保留。

- 原始会话：`output/dst-demo/take3/terminal.cast`、`take4/terminal.cast`。
- 原始脚本、录像、逐帧测量与日志：`output/dst-demo/generated/`。
- 启动覆盖配置：`output/dst-demo/recording.patch.yml`。
- 合成脚本：本地 `output/media-production/dst/build.py`，依赖解码后的会话帧和原始录像，不随成片提交。
- [agent_scene.py](agent_scene.py) 是原样存档；复现时复制到新的输出目录，再用已安装仿真依赖的 Python 运行。

已检查新录像与两支成片的完整解码，并抽查输入任务、读接口、写脚本、运行结果和仿真画面。
