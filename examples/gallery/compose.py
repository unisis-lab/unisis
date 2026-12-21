"""Compose capability evidence from original renders and measured run data."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#0c1521"
FG = "#edf3fa"
MUTED = "#9db1c6"
ACCENT = "#67dac8"


def font(size, path=None):
    default = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    path = path or (default if default.exists() else None)
    return (
        ImageFont.truetype(str(path), size)
        if path
        else ImageFont.load_default(size=size)
    )


def card(title, subtitle, font_path=None):
    canvas = Image.new("RGB", (1600, 660), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 28), title, font=font(36, font_path), fill=FG)
    draw.text((40, 82), subtitle, font=font(22, font_path), fill=MUTED)
    return canvas


def label(canvas, xy, text, size=22, color=MUTED, font_path=None):
    ImageDraw.Draw(canvas).text(xy, text, font=font(size, font_path), fill=color)


def picture(canvas, source, box):
    # Fit the complete image while retaining its aspect ratio.
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            original = image.convert("RGB")
    else:
        original = source.convert("RGB")
    x, y, w, h = box
    ImageDraw.Draw(canvas).rectangle((x, y, x + w - 1, y + h - 1), fill="#172332")
    scale = min(w / original.width, h / original.height)
    original = original.resize(
        (round(original.width * scale), round(original.height * scale)),
        Image.Resampling.LANCZOS,
    )
    canvas.paste(
        original, (x + (w - original.width) // 2, y + (h - original.height) // 2)
    )


def save(canvas, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return canvas


def compose_multiview(raw, output, font_path=None):
    raw = Path(raw)
    report = json.loads((raw / "report.json").read_text())
    if (
        report["physics_steps_between_captures"] != 0
        or report["cameras"]["wrist"]["mount"] != "fr3_hand"
    ):
        raise ValueError(
            "Multiview requires one frozen state and a link-mounted wrist camera"
        )
    canvas = card(
        "MULTI-VIEW / ONE ROBOT, THREE CAMERAS",
        "Franka FR3  /  two fixed external cameras + one camera attached to fr3_hand",
        font_path,
    )
    for i, (name, title, purpose) in enumerate(
        [
            ("front", "FRONT / FIXED", "Whole-arm workspace"),
            ("side", "SIDE / FIXED", "Gripper-to-object clearance"),
            (
                "wrist",
                "WRIST / HAND-MOUNTED",
                "Fingers and target, moving with the hand",
            ),
        ]
    ):
        tile(canvas, i, raw / f"{name}.png", title, purpose, font_path)
    label(
        canvas,
        (40, 614),
        f"GENESIS / same state at {report['time_s']:.2f} s / no physics steps between captures",
        20,
        ACCENT,
        font_path,
    )
    return save(canvas, output)


def tile(canvas, column, source, title, caption, font_path=None):
    x = 40 + column * 520
    picture(canvas, source, (x, 140, 480, 360))
    label(canvas, (x, 522), title, 24, FG, font_path)
    label(canvas, (x, 560), caption, 20, MUTED, font_path)


def chart(output, draw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
        fig.patch.set_facecolor("#172332")
        ax.set_facecolor("#172332")
        draw(fig, ax)
        fig.savefig(output, dpi=150)
        plt.close(fig)
    return output


def compose_tactile(raw, output, font_path=None):
    with np.load(raw / "tactile.npz") as data:
        displacement = np.linalg.norm(data["displacement"], axis=-1) * 1000
        times = data["time_s"]
        shape = tuple(data["grid_shape"].astype(int))
        if str(data["mode"]) != "contact" or not np.isfinite(displacement).all():
            raise ValueError("Expected finite contact-depth measurements")
    peak = int(np.argmax(displacement.max(axis=1)))

    def heatmap(fig, ax):
        ax.remove()
        axes = fig.subplots(1, 2)
        fig.suptitle("Contact depth per probe (mm)", fontsize=15)
        for panel, index, title in zip(axes, (0, -1), ("BEFORE", "SETTLED")):
            values = displacement[index].reshape(shape)
            panel.imshow(
                values, cmap="magma", vmin=0, vmax=displacement.max(), aspect="auto"
            )
            panel.set_title(f"{title} / {times[index]:.3f} s", fontsize=12)
            panel.set(xticks=[], yticks=[])
            panel.set_xticks(np.arange(shape[1] + 1) - 0.5, minor=True)
            panel.set_yticks(np.arange(shape[0] + 1) - 0.5, minor=True)
            panel.grid(which="minor", color=BG, linewidth=1)
            panel.tick_params(which="minor", bottom=False, left=False)
            count = np.count_nonzero(values > 1e-5)
            panel.set_xlabel(f"{count} / {values.size} in contact", fontsize=12)
            for row, column in np.ndindex(values.shape):
                panel.text(
                    column,
                    row,
                    f"{values[row, column]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=BG
                    if values[row, column] > displacement.max() * 0.65
                    else "white",
                )

    def history(fig, ax):
        maxima = displacement.max(axis=1)
        ax.plot(times, maxima, color=ACCENT, linewidth=2)
        ax.scatter([times[peak], times[-1]], [maxima[peak], maxima[-1]], color=ACCENT)
        ax.annotate(
            f"Impact peak {maxima[peak]:.2f} mm",
            (times[peak], maxima[peak]),
            xytext=(12, -10),
            textcoords="offset points",
            fontsize=12,
        )
        ax.annotate(
            f"Settled {maxima[-1]:.2f} mm",
            (times[-1], maxima[-1]),
            xytext=(-8, 15),
            textcoords="offset points",
            ha="right",
            fontsize=12,
        )
        ax.set(xlabel="Simulation time (s)", ylabel="Maximum contact depth (mm)")
        ax.margins(y=0.15)

    grid = chart(output.parent / "tactile-grid.png", heatmap)
    trace = chart(output.parent / "tactile-history.png", history)
    canvas = card(
        "TACTILE / CONTACT-DEPTH PROBES",
        "Flat box on floor / 24 probes on its bottom face detect contact together",
        font_path,
    )
    tile(
        canvas,
        0,
        raw / "tactile.png",
        "CONTACT SCENE",
        "Probes are on the bottom face",
        font_path,
    )
    tile(
        canvas,
        1,
        grid,
        "BEFORE / SETTLED",
        "Same scale / numbers are depth in mm",
        font_path,
    )
    tile(
        canvas, 2, trace, "DEPTH OVER TIME", f"{len(times)} recorded samples", font_path
    )
    label(
        canvas,
        (40, 614),
        "UNIFORM CONTACT / flat face on a flat floor / depth signal, not pressure or force",
        20,
        ACCENT,
        font_path,
    )
    return save(canvas, output)


def compose_tactile_grasp(run, output, font_path=None):
    report = json.loads((run / "report.json").read_text())
    if report.get("passed") is not True:
        raise ValueError(
            "Tactile gallery requires verified localized contact and physical lift"
        )
    with np.load(run / "readings.npz") as data:
        depth = np.linalg.norm(data["displacement"], axis=-1) * 1000
        times = data["time_s"]
        heights = (
            data["sphere_position"][:, 2]
            - report["table_height_m"]
            - report["sphere_radius_m"]
        )
        shape = tuple(data["grid_shape"])
    counts = (depth > report["contact_threshold_m"] * 1000).sum(axis=-1)
    maximum = float(depth.max())
    snapshots = report["snapshots"]

    def maps(index):
        def draw(fig, ax):
            ax.remove()
            axes = fig.subplots(1, 2)
            for side, (panel, title) in enumerate(
                zip(axes, ("LEFT FINGER", "RIGHT FINGER"))
            ):
                heat = panel.imshow(
                    depth[index, side].reshape(shape),
                    cmap="magma",
                    vmin=0,
                    vmax=maximum,
                    interpolation="nearest",
                )
                panel.set_title(title, fontsize=12)
                panel.set(xticks=[], yticks=[])
                panel.set_xlabel(
                    f"{counts[index, side]} / {depth.shape[-1]} active", fontsize=12
                )
            fig.colorbar(
                heat,
                ax=list(axes),
                orientation="horizontal",
                fraction=0.08,
                pad=0.12,
                label="Contact depth (mm) / shared scale",
            )

        return draw

    def history(fig, ax):
        ax.remove()
        axes = fig.subplots(2, 1, sharex=True)
        for side, color, name in [(0, ACCENT, "Left"), (1, "#ffb56b", "Right")]:
            axes[0].plot(
                times,
                counts[:, side],
                color=color,
                label=name,
                linewidth=2,
                linestyle="-" if side == 0 else "--",
            )
        axes[0].set_ylabel("Active probes")
        axes[0].legend(frameon=False, fontsize=10, loc="upper left")
        axes[1].plot(times, heights * 1000, color=ACCENT, linewidth=2)
        axes[1].set(xlabel="Simulation time (s)", ylabel="Lift above table (mm)")
        for panel in axes:
            panel.set_facecolor("#172332")
            panel.axvline(
                times[snapshots["gripped"]], color="white", linestyle=":", alpha=0.5
            )

    index = snapshots["lifted"]
    heat = chart(output.parent / "tactile-fingers.png", maps(index))
    trace = chart(output.parent / "tactile-grasp-history.png", history)
    canvas = card(
        "TACTILE / GRIP A CURVED OBJECT",
        "Franka / two 12 x 12 finger arrays / free sphere held by physical contact",
        font_path,
    )
    tile(
        canvas,
        0,
        run / "lifted.png",
        "GRIP AND LIFT",
        "Sphere held above the table",
        font_path,
    )
    tile(
        canvas,
        1,
        heat,
        "LOCAL CONTACT PATCHES",
        f"Left {counts[index, 0]} / right {counts[index, 1]} active probes",
        font_path,
    )
    tile(
        canvas,
        2,
        trace,
        "CONTACT TO LIFT",
        "Measured contact counts and sphere height",
        font_path,
    )
    label(
        canvas,
        (40, 614),
        f"VERIFIED / lift {heights[-1] * 1000:.0f} mm / 1 mm probe radius / contact depth, not pressure",
        20,
        ACCENT,
        font_path,
    )
    save(canvas, output)

    # Companion sequence keeps the original scene and its sensor maps time-aligned.
    scene_row = card(
        "TACTILE / CLOSING SEQUENCE",
        "Open gripper, first contact, then settled grip / identical camera and color scale",
        font_path,
    )
    sensor_row = card(
        "TACTILE / MEASURED PATCH EVOLUTION",
        "Both fingers at the exact simulation states pictured above",
        font_path,
    )
    for column, (name, title) in enumerate(
        [
            ("open", "01 / OPEN"),
            ("first-contact", "02 / FIRST CONTACT"),
            ("gripped", "03 / GRIPPED"),
        ]
    ):
        index = snapshots[name]
        tile(
            scene_row,
            column,
            run / f"{name}.png",
            title,
            f"Simulation time {times[index]:.2f} s",
            font_path,
        )
        heat = chart(output.parent / f"tactile-{name}.png", maps(index))
        tile(
            sensor_row,
            column,
            heat,
            title,
            f"Peak depth {depth[index].max():.2f} mm",
            font_path,
        )
    sequence = Image.new("RGB", (1600, 1344), "#07101a")
    sequence.paste(scene_row, (0, 0))
    sequence.paste(sensor_row, (0, 684))
    save(sequence, output.parent / "tactile-sequence.png")
    return canvas


def compose_teleop(raw, output, font_path=None):
    report = json.loads((raw / "keyboard.json").read_text())
    if report["mode"] != "input_replay" or report["steps"] != 150:
        raise ValueError("Gallery expects the complete 150-step keyboard replay")
    canvas = card(
        "TELEOP / INPUT TO ROBOT MOTION",
        "Same camera at each stage / keyboard inputs drive translation and gripper closure",
        font_path,
    )
    delta = np.array(report["ee_displacement_m"]) * 1000

    def motion(fig, ax):
        bars = ax.barh(["X", "Y", "Z"], delta, color=ACCENT, height=0.5)
        ax.bar_label(bars, labels=[f"{v:+.1f}" for v in delta], padding=6, fontsize=13)
        ax.set(xlabel="Measured end-effector displacement (mm)")
        ax.margins(x=0.2)
        ax.invert_yaxis()

    chart(output.parent / "teleop-motion.png", motion)
    raised = np.asarray(report["raised_ee_position_m"])
    rise = (raised - report["initial_ee_position_m"]) * 1000
    sideways = (np.asarray(report["final_ee_position_m"]) - raised) * 1000
    tile(
        canvas,
        0,
        raw / "keyboard-start.png",
        "01 / START",
        "Open gripper / fixed close-up camera",
        font_path,
    )
    tile(
        canvas,
        1,
        raw / "keyboard-raised.png",
        "02 / N: MOVE UP",
        f"Measured rise: {rise[2]:+.1f} mm / open",
        font_path,
    )
    tile(
        canvas,
        2,
        raw / "keyboard.png",
        "03 / LEFT + CLOSE",
        f"Measured Y motion: {sideways[1]:+.1f} mm",
        font_path,
    )
    label(
        canvas,
        (40, 614),
        "INPUT REPLAY / N (+Z), Left (+Y), close gripper / not a live operator recording",
        20,
        ACCENT,
        font_path,
    )
    return save(canvas, output)


def compose_policy(run, output, font_path=None):
    report = json.loads((run / "report.json").read_text())
    if not (
        report.get("success") is True
        and report.get("backend") == "genesis"
        and report.get("released_stable_steps", 0) >= 20
    ):
        raise ValueError(
            "Policy panel requires verified released, stable Genesis placement"
        )
    canvas = card(
        "PI0.5 / MODEL-DRIVEN PICK AND PLACE",
        "Task: pick the alphabet soup and place it in the basket / experimental Genesis transfer",
        font_path,
    )
    with np.load(run / "initial_observation.npz") as initial:
        before = Image.fromarray(initial["raw_front"])
    tile(canvas, 0, before, "BEFORE", "Raw front camera / 256 x 256", font_path)
    tile(
        canvas, 1, run / "final_image.png", "AFTER", "Same raw front camera", font_path
    )
    tile(
        canvas,
        2,
        run / "final_image2.png",
        "AFTER / WRIST CAMERA",
        "Raw wrist view / object in the basket",
        font_path,
    )
    label(
        canvas,
        (40, 614),
        f"VERIFIED RUN / {report['steps']} actions / released + stable for {report['released_stable_steps']} ticks at 20 Hz",
        20,
        ACCENT,
        font_path,
    )
    return save(canvas, output)


def compose_dataset(run, output, font_path=None):
    report = json.loads((run / "report.json").read_text())
    if (
        report.get("passed") is not True
        or report["decoded_rgb_frames"] != report["frames"]
    ):
        raise ValueError(
            "Dataset gallery requires verified action replay and RGB decoding"
        )
    with np.load(run / "replay-errors.npz") as data:
        times = data["time_s"]
        recorded = data["recorded_state"][:, 0]
        replayed = recorded + data["error"][:, 0]

    def trajectory(fig, ax):
        ax.plot(
            times,
            np.rad2deg(recorded),
            color=ACCENT,
            linewidth=3,
            label="Recorded state",
        )
        ax.plot(
            times,
            np.rad2deg(replayed),
            color="white",
            linestyle="--",
            linewidth=1.5,
            label="Replayed state",
        )
        ax.set(xlabel="Simulation time (s)", ylabel="First arm joint (degrees)")
        ax.legend(frameon=False)

    plot = chart(output.parent / "dataset-trajectory.png", trajectory)
    canvas = card(
        "LEROBOT / RECORD AND REPLAY",
        "LeRobot v3 / joint states + absolute joint targets + RGB video / 20 Hz",
        font_path,
    )
    tile(
        canvas,
        0,
        run / "record.png",
        "01 / RECORD",
        f"{report['frames']} frames / local Parquet + MP4",
        font_path,
    )
    tile(
        canvas,
        1,
        run / "replay.png",
        "02 / REPLAY ACTIONS",
        "New simulation / commands read from disk",
        font_path,
    )
    tile(
        canvas,
        2,
        plot,
        "03 / COMPARE TRAJECTORIES",
        f"Max arm error: {report['max_arm_error_rad']:.2e} rad",
        font_path,
    )
    label(
        canvas,
        (40, 614),
        f"VERIFIED / {report['frames']} RGB frames decoded / all 9 joint states checked / same-backend replay",
        20,
        ACCENT,
        font_path,
    )
    return save(canvas, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("outputs/gallery/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/gallery/examples.png")
    )
    parser.add_argument("--font", type=Path)
    parser.add_argument("--policy-run", type=Path)
    parser.add_argument(
        "--tactile-run",
        type=Path,
        help="Verified sphere-grasp tactile run; replaces the flat-box panel",
    )
    parser.add_argument(
        "--dataset-run",
        type=Path,
        help="Verified LeRobot record/replay evidence directory",
    )
    parser.add_argument(
        "--microduck-report", type=Path, default=Path("outputs/microduck/report.json")
    )
    args = parser.parse_args()
    out = args.output.parent
    out.mkdir(parents=True, exist_ok=True)
    camera = compose_multiview(
        args.raw / "robot-cameras", out / "multiview.png", args.font
    )
    tactile = (
        compose_tactile_grasp(args.tactile_run, out / "tactile.png", args.font)
        if args.tactile_run
        else compose_tactile(args.raw, out / "tactile.png", args.font)
    )
    teleop = compose_teleop(args.raw, out / "teleop.png", args.font)
    duck = json.loads(args.microduck_report.read_text())
    if duck["fell"] or duck["backend"] != "genesis":
        raise ValueError(
            "Microduck panel requires a verified Genesis walk without falling"
        )
    # Three static robot portraits identify scenes; motion claims cite run data.
    robots = card(
        "ROBOTS / CONTROL AND POLICY SCENES",
        "Original final-state renders / static images identify the scenes, not the full trajectories",
        args.font,
    )
    for i, (name, title, description) in enumerate(
        [
            ("so101", "SO101 / JOINT CONTROL", "Named joints + gripper"),
            ("franka", "FRANKA / IK", "End-effector target tracking"),
            (
                "microduck",
                "MICRODUCK / ONNX",
                f"Measured walk: {duck['displacement_m'][0]:.2f} m forward",
            ),
        ]
    ):
        tile(robots, i, args.raw / f"{name}.png", title, description, args.font)
    label(
        robots,
        (40, 614),
        f"MICRODUCK / upstream Genesis {duck['genesis_version']} / {duck['steps'] / duck['control_hz']:.1f} s / no fall / max tilt {duck['maximum_tilt_deg']:.1f} degrees",
        20,
        ACCENT,
        args.font,
    )
    save(robots, out / "robots.png")
    cards = [camera, robots, tactile, teleop]
    if args.dataset_run:
        cards.append(compose_dataset(args.dataset_run, out / "dataset.png", args.font))
    if args.policy_run:
        cards.append(compose_policy(args.policy_run, out / "policy.png", args.font))
    # Every capability uses the same row height and three aligned image frames.
    height = 200 + len(cards) * 684 + 60
    gallery = Image.new("RGB", (1680, height), "#07101a")
    label(gallery, (80, 42), "UNISIS / ROBOTICS EXAMPLES", 43, FG, args.font)
    label(
        gallery,
        (80, 108),
        "ROBOTS   /   SENSING   /   TELEOPERATION   /   MODEL INFERENCE",
        20,
        ACCENT,
        args.font,
    )
    for index, panel in enumerate(cards):
        gallery.paste(panel, (40, 180 + index * 684))
    label(
        gallery,
        (80, height - 56),
        "Original physics renders + measured evidence. Full images retained; square inputs are letterboxed.",
        19,
        font_path=args.font,
    )
    save(gallery, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
