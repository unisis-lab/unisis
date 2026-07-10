# 录制视频前 可以预览选一个好的视角
uv run python examples/synthesis/scene_yaml/load_scene_yaml.py \
  --scene-yaml examples/lab/franka_0_alphabet_soup_basket.yaml \
  --print-camera

# 然后录制一个带有mask的视频
uv run python examples/paper_tools/record_franka_segment_video.py \
  --foreground-entities franka alphabet_soup_1 \
  --output-dir output/Paper/record_video \
  --camera-pos -0.7249 -0.9894 1.4632 --camera-lookat -0.2102 -0.2505 1.0283 --camera-fov 40.00


# 然后抽帧 渲染
uv run python examples/paper_tools/render_segmented_frames.py \
    output/Paper/record_video/rgb.mp4 \
    output/Paper/record_video/mask.mp4 \
    output/Paper/record_video/figure.png \
    --background-frame 360 \
    --frames 360 450 540\
    --opacities 0.05 0.05 1.0