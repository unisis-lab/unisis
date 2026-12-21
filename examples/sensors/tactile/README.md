# Tactile sensing

Genesis only. Sensor values are contact depth mapped to displacement in metres,
not force or pressure. Probe radius affects the values; readings are gated by
solver contact.

## Sphere grasp

```sh
uv run python -m examples.sensors.tactile.grasp_sphere
```

Franka lifts a free sphere using two 12 × 12 finger sensor grids.
The run records 720 samples at 100 Hz. Checks cover open-gripper zero readings,
spatially varying contact, geometric depth consistency and a sustained lift.

Outputs in `outputs/tactile-sphere/`:
- `open.png`, `first-contact.png`, `gripped.png`, `lifted.png`
- `readings.npz`: sensor and pose histories, timestamps and probe geometry
- `report.json`: contact, lift and pass/fail results

Use `--output` to change the directory and `-v` for the native viewer.
Execution is CPU/headless by default; UnisisRender is not enabled.
The [gallery](../../gallery/) can compose the images and sensor maps.

## Flat-contact and interactive examples

```sh
uv run python -m examples.sensors.tactile.tactile_demo --cpu --no-client --steps 300 --verify-contact --output outputs/tactile/readings.npz --screenshot outputs/gallery/raw/tactile.png
uv run python -m examples.sensors.tactile.franka_demo --cpu -v --no-client
```

The flat-contact demo drops a box with a 4 × 6 probe grid onto the floor.
The Franka demo adds finger sensors and keyboard control; see its module
docstring for key bindings.
