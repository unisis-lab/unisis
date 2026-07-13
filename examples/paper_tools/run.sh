# 生成场景 + 物体高亮
uv run python examples/synthesis/scene_yaml/load_scene_yaml.py \
  --scene-yaml output/new_generate_scene/004_living_room/scene.yaml \
  --add-ground \
  --print-camera

## 渲染物体高亮
uv run python examples/paper_tools/render_scene_highlight.py \
  --scene-yaml output/new_generate_scene/004_living_room/scene.yaml \
  --output output/Paper/004_living_room_remote_highlight.png \
  --entities coffee_table remote_control \
  --modes highlight box \
  --colors 135 206 235 255 80 80 \
  --box-thickness 3 \
  --glow-radius 18 \
  --camera-pos 2.5569 1.9767 1.6836 \
  --camera-lookat 1.8140 1.4024 1.3397 \
  --camera-fov 40.00

# 生成动作图

## 录制视频前 可以预览选一个好的视角
uv run python examples/synthesis/scene_yaml/load_scene_yaml.py \
  --scene-yaml examples/lab/franka_0_alphabet_soup_basket.yaml \
  --add-ground  \
  --print-camera



## 然后录制一个带有mask的视频
uv run python examples/paper_tools/record_franka_segment_video.py \
  --foreground-entities franka alphabet_soup_1 \
  --output-dir output/Paper/record_video \
  --camera-pos -0.7249 -0.9894 1.4632 --camera-lookat -0.2102 -0.2505 1.0283 --camera-fov 40.00


## 然后抽帧 渲染
uv run python examples/paper_tools/render_segmented_frames.py \
    output/Paper/record_video/rgb.mp4 \
    output/Paper/record_video/mask.mp4 \
    output/Paper/record_video/figure.png \
    --background-frame 360 \
    --frames 360 450 540\
    --opacities 0.05 0.05 1.0

# 数据集渲染
# 依旧先找一个视角 同上
uv run python examples/synthesis/scene_yaml/load_scene_yaml.py \
  --scene-yaml output/new_generate_scene/011_living_room/scene.yaml \
  --add-ground  \
  --print-camera

## 录制视频
#### libero
uv run python examples/synthesis/libero/record_task_run.py \
        examples/synthesis/libero/libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket.yaml.py \
        --camera-pos 2.0 0.0 2.5 \
        --camera-lookat 0.0 0.0 0.8 \
        --camera-res 1280 720 \
        --record-fps 60 --seed 0

#### generated
  uv run python examples/paper_tools/record_agent_script.py \
  output/agent_scripts/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml_20260707_011012.py \
  --output output/Paper/record_video/agent_task.mp4 \
  --camera-pos 2.0000 0.0000 2.5000 --camera-lookat 1.2381 0.0000 1.8524 --camera-fov 40.00
## 切片
uv run python examples/paper_tools/extract_video_frames.py \
  output/libero_task_recordings/open_the_top_drawer_and_put_the_bowl_inside_yaml_20260711_232010.mp4 \
  output/Paper/record_video/agent_data \
  --times 2 8 19



