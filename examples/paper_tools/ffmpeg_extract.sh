input_dir="output/Paper/Render_video/libero_qwen2/videos"
output_dir="output/Paper/Figure4/libero2"
times=(1 2 5 10 15)

for time in "${times[@]}"; do
  time_dir="${output_dir}/time${time}"
  mkdir -p "$time_dir"

  for video in "$input_dir"/*.mp4; do
    name="$(basename "$video" .mp4)"

    ffmpeg -hide_banner -loglevel error \
      -ss "$time" \
      -i "$video" \
      -frames:v 1 \
      -n "$time_dir/${name}.png"
  done
done