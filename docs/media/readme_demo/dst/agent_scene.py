"""Real Genesis physics: frame i samples t=(i+1)/30 s, i=0..179."""
from pathlib import Path
import json
import subprocess

import numpy as np
from unisis import Unisis
from unisis.engine.config import Device, SimOptionsConfig

OUT = Path(__file__).resolve().parent
FPS, FRAMES = 30, 180
DT, STEPS_PER_FRAME = 1 / 120, 4


def main():
    sim = Unisis(backend="genesis", device=Device.CPU, service=None)
    sim.initialize(precision="32")
    sim.add_entity({"id": "ground", "type": "plane", "position": [0, 0, 0],
                    "surface_color": [0.65, 0.68, 0.72]})
    for name, x, color in (
        ("red_cube", -0.36, [0.9, 0.12, 0.10]),
        ("green_cube", 0, [0.12, 0.72, 0.26]),
        ("blue_cube", 0.36, [0.12, 0.32, 0.95]),
    ):
        sim.add_entity({"id": name, "type": "box", "size": [0.32] * 3,
                        "position": [x, 0, 0.16], "density": 600,
                        "collision": True, "surface_color": color})
    sim.add_entity({"id": "ball", "type": "sphere", "radius": 0.14,
                    "position": [0, 0, 1.45], "density": 500,
                    "collision": True, "surface_color": [1.0, 0.68, 0.05]})
    sim.create_scene(auto_build=False, show_viewer=False, enable_unity_sync=False,
                     add_default_ground=False,
                     sim_options=SimOptionsConfig(dt=DT, substeps=2, gravity=(0, 0, -9.81)))
    camera = sim.add_scene_camera({"pos": [1.65, -3.0, 1.85],
                                   "lookat": [0, 0, 0.72], "res": [960, 720],
                                   "fov": 38, "GUI": False, "output": ["rgb"]})
    sim.build_scene()
    ball = sim.get_entity("ball")
    positions = []
    video = OUT / "scene.mp4"
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x720",
               "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i in range(FRAMES):
            for _ in range(STEPS_PER_FRAME):
                sim.step()
            rgb = np.asarray(sim.get_sensor_output(camera)["rgb"])
            assert rgb.shape == (720, 960, 3) and rgb.dtype == np.uint8, (rgb.shape, rgb.dtype)
            encoder.stdin.write(np.ascontiguousarray(rgb).tobytes())
            p = ball.get_pos()
            if hasattr(p, "detach"):
                p = p.detach().cpu().numpy()
            positions.append({"frame": i, "video_time_s": i / FPS,
                              "simulation_time_s": (i + 1) / FPS,
                              "ball_position": np.asarray(p).reshape(-1).tolist()})
            if (i + 1) % 30 == 0:
                print(f"Recorded {i + 1}/{FRAMES} frames; simulation time {(i + 1) / FPS:.2f}s", flush=True)
    finally:
        encoder.stdin.close()
        code = encoder.wait()
        sim.close_scene()
    assert code == 0, f"ffmpeg exited with {code}"
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration:format=duration,size",
        "-of", "json", str(video)], text=True))
    stream = probe["streams"][0]
    physics_ok = positions[0]["ball_position"][2] > 1.4 and 0.43 < positions[-1]["ball_position"][2] < 0.49
    success = (int(stream["nb_read_frames"]) == FRAMES
               and stream["width"] == 960 and stream["height"] == 720
               and stream["avg_frame_rate"] == "30/1"
               and abs(float(probe["format"]["duration"]) - 6) < 0.001 and physics_ok)
    result = {"success": success, "backend": "genesis", "device": "CPU",
              "video": str(video), "ffprobe": probe, "physics_check_passed": physics_ok,
              "simulation": {"dt_s": DT, "steps_per_frame": STEPS_PER_FRAME,
                             "total_steps": FRAMES * STEPS_PER_FRAME, "duration_s": 6,
                             "frame_time_mapping": "zero-based frame i: video PTS=i/30 s, physics time=(i+1)/30 s"},
              "frames": positions}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"success": success, "ffprobe": probe}, indent=2), flush=True)
    assert success, "Video or physics verification failed; see result.json"


if __name__ == "__main__":
    main()
