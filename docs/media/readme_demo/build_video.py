"""Build the README edit from the actual macOS window recording and phase log.

Run on macOS with ffmpeg, Pillow, numpy and imageio available. The crop matches
our 3248x2006 window recording; adjust it for a different window size.
"""

import argparse
import json
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("recording", type=Path)
parser.add_argument(
    "--output", type=Path, default=Path("docs/media/unisis-agent-demo.mp4")
)
args = parser.parse_args()
events = json.loads(args.recording.with_suffix(".events.json").read_text())
result = json.loads(args.recording.with_suffix(".result.json").read_text())
assert result["success"] is True
end = next(e["seconds"] for e in events if e["label"].startswith("Verified:")) + 3
speed = end / 24
normalized = args.recording.with_name("edited-motion.mp4")
subprocess.run(
    [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-t",
        str(end),
        "-i",
        str(args.recording),
        "-vf",
        f"crop=1700:956:850:450,scale=1280:720,setpts=(PTS-STARTPTS)/{speed},fps=24",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        str(normalized),
    ],
    check=True,
)
font_root = Path("/System/Library/Fonts/Supplemental")


def font(size, bold=False):
    return ImageFont.truetype(
        str(font_root / ("Arial Bold.ttf" if bold else "Arial.ttf")), size
    )


mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22)
bg, ink, muted, accent = "#111b20", "#f2f5f4", "#a9b8be", "#a9ebcb"
reader = imageio.get_reader(normalized)
first = Image.fromarray(reader.get_data(0))
args.output.parent.mkdir(parents=True, exist_ok=True)
writer = imageio.get_writer(
    str(args.output), fps=24, codec="libx264", quality=8, macro_block_size=1
)


def frame_base(scene, active, caption, note):
    canvas = Image.new("RGB", (1280, 864), bg)
    canvas.paste(scene, (0, 88))
    d = ImageDraw.Draw(canvas)
    d.text((28, 23), "UNISIS", font=font(32, True), fill=ink)
    for i, label in enumerate(["Scene", "pi agent", "Unisis", "UnisisRender"]):
        x = 390 + i * 210
        d.text(
            (x, 29), label, font=font(22, True), fill=accent if i in active else muted
        )
        if i < 3:
            d.text((x + 165, 28), "›", font=font(24), fill=muted)
    d.text((28, 828), caption, font=font(22, True), fill=ink)
    d.text((990, 832), note, font=font(16), fill=muted)
    return canvas


def hold(im, seconds):
    a = np.asarray(im)
    for _ in range(round(seconds * 24)):
        writer.append_data(a)


intro = frame_base(
    first, [0], "01  A task in a simulated workspace", "Actual UnisisRender capture"
)
d = ImageDraw.Draw(intro)
d.rounded_rectangle((28, 635, 1252, 780), radius=14, fill=bg)
d.text((52, 653), "YOUR INSTRUCTION", font=font(16, True), fill=accent)
d.text(
    (52, 689),
    "Put the alphabet soup can into the basket.",
    font=font(38, True),
    fill=ink,
)
d.text(
    (52, 740),
    "Franka arm · grocery objects · physical contact",
    font=font(20),
    fill=muted,
)
hold(intro, 3)
intro.save(args.output.with_suffix(".poster.png"))
agent = frame_base(
    first,
    [1],
    "02  pi reads the scene and writes an executable task",
    "Actual generated code excerpt",
)
d = ImageDraw.Draw(agent)
d.rounded_rectangle((28, 116, 1252, 786), radius=14, fill=bg)
d.text((58, 145), "pi  /  scene-aware task generation", font=font(30, True), fill=ink)
d.text((58, 199), "alphabet_soup_1  →  basket_1", font=font(24), fill=accent)
d.text(
    (58, 246),
    "Existing manipulation primitives, selected from the repository.",
    font=font(23),
    fill=muted,
)
code = [
    "grasp_object(env, ALPHABET_SOUP_NAME, ...)",
    "close_gripper(env)",
    "move_relative_pose(env, position=(0.0, 0.0, 0.2))",
    "put_into_region(env, ..., target_object_name=BASKET_NAME, ...)",
    "open_gripper(env)",
    "success = check_alphabet_soup_in_basket(env)",
]
for i, line in enumerate(code):
    d.text((60, 324 + 58 * i), line, font=mono, fill=accent if i == 5 else ink)
d.text(
    (58, 719),
    "Then execute the generated Python against the running scene.",
    font=font(23),
    fill=muted,
)
hold(agent, 5)
last = None
for i, a in enumerate(reader):
    source_time = i / 24 * speed
    eligible = [e for e in events if e["seconds"] <= source_time]
    label = (
        eligible[-1]["label"] if eligible else "A real task in a simulated workspace"
    )
    last = frame_base(
        Image.fromarray(a), [2, 3], "03  " + label, f"Window recording · {speed:.1f}×"
    )
    writer.append_data(np.asarray(last))
reader.close()
hold(last, 1)
writer.close()
print(args.output)
