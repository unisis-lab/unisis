#!/usr/bin/env bash

set -uo pipefail

usage() {
    echo "Usage: $0 DIRECTORY [--overwrite]"
    echo "Convert MP4 files directly inside DIRECTORY to H.264 (no recursion)."
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage >&2
    exit 2
fi

video_dir=$1
overwrite=false

if [[ $# -eq 2 ]]; then
    if [[ $2 != "--overwrite" ]]; then
        usage >&2
        exit 2
    fi
    overwrite=true
fi

if [[ ! -d $video_dir ]]; then
    echo "Error: directory does not exist: $video_dir" >&2
    exit 2
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Error: ffmpeg is not available on PATH." >&2
    exit 2
fi

shopt -s nullglob nocaseglob
videos=("$video_dir"/*.mp4)

converted=0
skipped=0
failed=0
found=0

for source in "${videos[@]}"; do
    if [[ $source == *_h264.mp4 ]]; then
        continue
    fi

    ((found += 1))
    destination="${source%.*}_h264.mp4"

    if [[ -e $destination && $overwrite == false ]]; then
        echo "Skip (exists): $destination"
        ((skipped += 1))
        continue
    fi

    echo "Convert: $source -> $destination"
    if ffmpeg \
        -hide_banner \
        -loglevel error \
        -y \
        -i "$source" \
        -map 0:v:0 \
        -map '0:a?' \
        -c:v libx264 \
        -preset fast \
        -crf 23 \
        -pix_fmt yuv420p \
        -movflags +faststart \
        -c:a aac \
        "$destination"; then
        ((converted += 1))
    else
        echo "Failed: $source" >&2
        ((failed += 1))
    fi
done

if ((found == 0)); then
    echo "No MP4 files found directly inside: $video_dir"
fi

echo "Done: converted=$converted, skipped=$skipped, failed=$failed"
((failed == 0))
