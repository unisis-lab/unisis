# Genesis 与 UnisisRender 同屏对比

[查看视频](../genesis-vs-unisisrender.mp4) · [封面](../genesis-vs-unisisrender.poster.png)

同一次 Genesis 仿真同时驱动默认视窗与 UnisisRender。场景为
`examples/lab/franka_0_alphabet_soup_basket.yaml`，执行本目录的 `agent_task.py`。
左侧是 Genesis 1.4.3 默认视窗，右侧是 UnisisRender 的 Unity 渲染视图。
机器人和任务物体来自同一仿真；右侧额外展示渲染器自带的室内环境。
两侧使用等价的相机位置、观察目标和 60° 垂直视场角，并统一画幅与裁切。
这用于比较渲染外观，不是渲染性能基准。

## 统一机位

| 参数 | Genesis | UnisisRender / Unity |
| --- | --- | --- |
| 相机位置 | `[-2.0, -1.5, 2.3]` | `[2.0, 2.3, 1.5]` |
| 观察目标 | `[0.0, 0.0, 0.9]` | `[0.0, 0.9, 0.0]` |
| 垂直视场角 | 60° | 60° |

坐标换算包含同步场景根节点的 X 轴翻转：Unity 世界坐标为
`(-Genesis.x, Genesis.z, -Genesis.y)`。Genesis 原始视窗为 1280×960；
Unity 原始内容区域为 3024×1726，先取中央约 4:3 区域并归一化到 1280×960。
随后两侧都裁取 `(80,72)` 起的 1120×840 区域并等比放大，避开边缘 UI。
没有对任何一侧单独翻转或拉伸；两侧统一以 4 倍速播放。

## 录制与处理

- 2026-11-02，在 macOS / Apple M3 Pro 上使用 Genesis CPU 运行。
- 两个 macOS 窗口分别录制，无桌面或音频采集；同一轮运行，未逐帧锁相。
- UnisisRender 保持前台。按 Escape 进入总览模式，隐藏 Pick and Place 任务牌。
- 原始录像均约 120 秒；两侧同时去掉前 3 秒，保留之后的 110 秒，再统一加速为 4 倍速，成片 27.5 秒。
- 裁掉窗口边框，添加中文标题和说明，标注 4 倍速，输出 2560×1104、30 FPS、H.264 MP4。
- 入篮检查通过；人工检查两侧 3、30、55、85、100 秒的关键帧，确认动作变化与无任务牌画面。

原始录像、任务事件、成功结果和本次录制脚本保存在本地忽略目录
`output/renderer_comparison/matched/`，合成脚本为
`output/renderer_comparison/matched/compose.sh`。

复录时先重启 UnisisRender，再启动新的仿真。此次发现渲染器跨运行重连后可能保留
上一次的静止姿态；开录前需核对初始姿态，录制后也应抽帧检查实际运动，不能仅凭
连接成功或任务断言通过认定视频有效。带牌子的首轮录像和重连后静止的第二轮录像
未用于成片；此前使用不同机位的成片也已由统一机位版本替换。
