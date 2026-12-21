# Cameras

## Robot-mounted views

```sh
uv run python -m examples.sensors.camera.robot_views
```

Genesis CPU, headless by default. One Franka FR3 has fixed front/side cameras
and a wrist camera attached to `fr3_hand`.

Captures are taken without intervening physics steps. The 1280 × 960 PNGs and
mount metadata are saved to `outputs/gallery/raw/robot-cameras/`; use
`--output` to change it. Add `-v` for the native viewer or `--client` for
UnisisRender streaming. Captures still use physics RGB.

Attached cameras are not implemented for MuJoCo or Newton.

## Fixed scene cameras

```sh
uv run python -m examples.sensors.camera.capture --views single
uv run python -m examples.sensors.camera.capture --views multi
```

Use `-b m|n|g` to select MuJoCo, Newton or Genesis. Defaults are Genesis CPU
and headless execution; `--gpu` and `-v` enable GPU and the native viewer.
Multi-view writes `front.png`, `side.png` and `top.png` to
`outputs/cameras/`. `--output` changes the directory; repeated runs overwrite images.

`--client --source unity` captures UnisisRender RGB and requires its
[readiness protocol](../../../docs/rendering.md#camera-output).
Unity capture is asynchronous and does not guarantee simultaneous camera exposures.

See also [video recording](../../basic/record_unity_video.py),
[gallery composition](../../gallery/) and [physical camera input](../../teleop/).
