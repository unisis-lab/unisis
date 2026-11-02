# Rendering and scene cameras

[Back to README](../README.md)

## UnisisRender / Unity

Unisis synchronizes simulations to the standalone **UnisisRenderApp**. The Python
package does not install this application. If it is not already installed,
download it from [unisis-lab/unisis-render-app](https://github.com/unisis-lab/unisis-render-app).
That repository is the distribution location for the application; it currently
contains a prebuilt macOS app for Intel and Apple silicon, not a Unity source project.
Public access is planned; until the repository is public, cloning requires access.

The renderer is optional and stays in a separate checkout, **not a submodule**.
From the Unisis repository root, install Git LFS and download it beside this repo:

```bash
git lfs install
git clone https://github.com/unisis-lab/unisis-render-app.git ../unisis-render-app
git -C ../unisis-render-app lfs pull
```

Reuse an existing `../unisis-render-app` checkout or installed app instead of
cloning over it. Keep `connections.yaml` beside `UnisisRenderApp.app`, including
when moving the app. No application build step is required. Other platforms need
a compatible renderer build; the supplied `.app` cannot run on Linux or Windows.

Set `connections[].host` to `127.0.0.1` and `connections[].port` to `8888` for the
example below (the distributed configuration currently uses port `9940`). Start
the simulation from the Unisis repository root:

```bash
uv run python -m examples.basic.stack_cubes_gnp -b g --cpu --unity-port 8888
```

Then launch the app from another terminal at the same repository root:

```bash
open ../unisis-render-app/UnisisRenderApp.app
```

Restart the app after editing `connections.yaml`. Verify that the backend reports
a client connection and that the cubes appear and update in the renderer; an
installed application alone does not verify synchronization. See the renderer's
[installation guide](https://github.com/unisis-lab/unisis-render-app#download-and-launch)
for its configuration and troubleshooting instructions.

The renderer connects to the Python service; `--no-client` disables that service
for examples that provide the flag. Physics runs in the selected simulation
backend. Unity supplies the separate rendered view.

For custom Unity integration, use the [Unity source](../unisis/app/unity) and
[connection template](../unisis/app/unity/connections.yaml.template). The source
includes URP and HDRP integration; materials and cameras must match the project.

See the [camera integration guide](../unisis/app/unity/camera/README.md) and
[agent-task capture notes](media/readme_demo/README.md) for the demo setup.
The README image is a static capture of a simulated lab, not a real robot feed.

## Newton scene cameras

Install Newton with `uv sync --extra newton`. Scene cameras render headlessly
through Newton 1.6's
[SensorTiledCamera](https://newton-physics.github.io/newton/1.6.0/api/_generated/newton.sensors.SensorTiledCamera.html),
on the simulation device, without an OpenGL viewer or Unity:

```python
from unisis import Unisis
from unisis.engine.config import Device

sim = Unisis(backend="newton", device=Device.CPU, service=None)
sim.initialize()
sim.add_entity({"id": "box", "type": "box", "size": [0.5, 0.5, 0.5],
                "position": [0, 0, 0.5]})
sim.create_scene(auto_build=False, show_viewer=False, enable_unity_sync=False)
try:
    camera = sim.add_scene_camera({
        "pos": [0, -3, 1], "lookat": [0, 0, 0.5], "up": [0, 0, 1],
        "res": [320, 240], "fov": 60, "near": 0.05, "far": 100,
        "output": ["rgb", "depth"],
    })
    sim.build_scene()
    sim.step()
    frame = sim.get_sensor_output(camera)
finally:
    sim.close_scene()
```

Register cameras before `build_scene()`. `res` is `[width, height]`; `fov` is
the vertical field of view in degrees. Frames contain NumPy RGB `uint8`
arrays shaped `(height, width, 3)` and optional `float32` depth arrays shaped
`(height, width)`. Depth is distance along the camera's forward axis in meters;
background and far-clipped pixels have depth `far` and black RGB. Omitting
`depth` from `output` returns `depth=None`. Frames reflect the current state,
including after reset. The first read initializes the renderer and may compile
Warp kernels. As with Genesis, `GUI=True` displays RGB and requested depth
previews on each frame read when a display is available, independently of
`show_viewer`. Scene closure releases the camera buffers and preview windows.
`debug=True` labels the preview; Newton uses the same renderer for all cameras.
Entity-attached Newton cameras remain unsupported.

## Mesh colors and textures

Mesh assets retain authored base colors and textures without backend-specific
material-grouping options in the scene YAML. Use the declared Genesis 1.4.3
dependency: older Genesis versions can collapse distinct GLB materials into the
first material. The adapter preserves Genesis's source-node collision grouping;
explicit grouping options still take precedence.

Newton scene cameras enable imported textures. Textured meshes with no authored
base-color factor use neutral white, and RGB textures receive an opaque alpha
channel required by the Newton camera. Existing RGBA textures and base-color
factors are preserved. `surface_color: [r, g, b]` explicitly replaces a mesh's
imported colors and textures on both backends. Lighting and shading can differ
between renderers; these rules preserve asset color inputs, not identical pixels.

