# Natural-language pick-and-place recording

This demonstration uses a simulated laboratory workspace with a Franka arm,
LIBERO grocery objects and a basket. It is not a physical robot recording or
photo-to-scene reconstruction.

The task is: **Put the alphabet soup can into the basket.**

The pi coding agent read the existing scene, manipulation example and goal
checker, then wrote [agent_task.py](agent_task.py). The maintained prompt
is [prompt.txt](prompt.txt). The checker now lives in the task demo; the script
import and prompt were updated after retiring the benchmark runner.
[provenance.json](provenance.json) retains the original tool-call history and
original script hash alongside the maintained script hash. This is agent-generated Python using existing
manipulation primitives; the model does not control every physics step.

The script executes against Genesis through Unisis. UnisisRender receives the
meshes and pose stream. The final task assertion checks the soup can's position
against the basket's containment region. The capture records the renderer's
actual window, without desktop or microphone capture.

The recording helper has been removed. The editing instructions below apply to
existing raw recordings.

## Edit and verify

[build_video.py](build_video.py) adds the task, an excerpt of pi's generated code,
phase labels and the verification result. Its crop is specific to the recorded
3248×2006 window; change that crop for a different window size. Motion is retimed
and the playback speed is labelled. The actual renderer frames are retained.

```bash
uv run python docs/media/readme_demo/build_video.py output/readme_demo/take.mov
```

Review the beginning, grasp, lift, release and final frames before publishing.
A successful physics assertion alone is insufficient: the visible recording
must also show the object moving from the table into the basket.

Raw recordings and full agent logs remain in ignored `output/readme_demo/`.
Only publish the validated MP4, GIF and poster in `docs/media/`.
