# Natural-language pick-and-place recording

This demonstration uses a simulated laboratory workspace with a Franka arm,
LIBERO grocery objects and a basket. It is not a physical robot recording or
photo-to-scene reconstruction.

The task is: **Put the alphabet soup can into the basket.**

The pi coding agent read the existing scene, manipulation example and goal
checker, then wrote [agent_task.py](agent_task.py). The exact generation prompt
is [prompt.txt](prompt.txt). This is agent-generated Python using existing
manipulation primitives; the model does not control every physics step.

The script executes against Genesis through Unisis. UnisisRender receives the
meshes and pose stream. The final task assertion checks the soup can's position
against the basket's containment region. The capture records the renderer's
actual window, without desktop or microphone capture.

## Record on macOS

1. Install the default simulation dependencies and initialize `assets`.
2. Configure UnisisRender with localhost port `9940`, cache profile
   `readme_pick_place`, scene offset `[0, 0, 0]`, focus camera offset
   `[2.0, 2.3, 1.5]`, and look-at offset `[0.0, 0.9, 0.0]`.
3. Start UnisisRender. Keep it in the foreground throughout the take: this
   downloaded Unity build pauses visible updates in the background.
4. Determine its window ID, then run from the repository root:

```bash
uv run python -m examples.paper_tools.record_unity_agent_task \
  examples/lab/franka_0_alphabet_soup_basket.yaml \
  docs/media/readme_demo/agent_task.py \
  --window-id WINDOW_ID --port 9940 --capture-seconds 120 \
  --output output/readme_demo/take.mov
```

The recorder writes phase timestamps and a success result beside the MOV.
Choose a new output filename for each take. macOS finalizes the video when the
capture duration expires; do not interrupt `screencapture` early.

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
