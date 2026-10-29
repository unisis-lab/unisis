# 视频与论文插图工具

这些工具用于录制已有场景、任务或 Agent 脚本，以及处理已录制的视频。
从仓库根目录运行；每个 Python 入口支持 `--help`。

| 目标 | 入口 |
| --- | --- |
| 录制静态场景 | `record_static_scene.py` |
| 录制 LIBERO 场景 / 任务 | `record_libero_scene.py` / `record_libero_task.py` |
| 批量录制 LIBERO 任务 | `record_libero_task_batch.py` |
| 录制 Agent 脚本 / 批量脚本 | `record_agent_script.py` / `record_agent_script_batch.py` |
| 录制 Franka 的 RGB 和分割视频 | `record_franka_segment_video.py` |
| 渲染物体高亮和包围盒 | `render_scene_highlight.py` |
| 按时间抽帧，可附加 mask 视频 | `extract_video_frames.py` |
| 提取 Agent 检查过程的帧 | `extract_agent_check_frames.py` |
| 将 RGB / mask 帧合成为动作图 | `render_segmented_frames.py` |
| 混合已有帧 | `blend_extracted_frames.py` |

先通过录制工具生成视频，再按实际时间点抽帧，例如：

```bash
uv run python -m examples.paper_tools.record_static_scene --help
uv run python -m examples.paper_tools.extract_video_frames \
  output/task.mp4 output/frames --times 1 2 5
```

仿真录制需要相应后端和场景资源，视频处理需要 OpenCV 等依赖。
上面的 `output/task.mp4` 是用户提供或录制的输入，不是仓库自带文件。
原来绑定个人生成目录、特定 figure 和视频分片的三个 shell 草稿已删除；
使用这些带参数的工具选择自己的输入和输出。
