# Rendering and scene cameras

[Back to README](../README.md)

## UnisisRender / Unity

Unisis can synchronize a running simulation to a separate Unity renderer. The
Python package does not install the UnisisRender application. Use an available
build, or integrate the [Unity source](../unisis/app/unity) into a Unity project.
The source includes URP and HDRP integration; pipeline-specific materials and
camera configuration must match the project.

For an existing renderer build, start with the
[connection configuration template](../unisis/app/unity/connections.yaml.template).
Place `connections.yaml` beside the application and match its host and port to
the Python simulation. For a local primitive scene on port 8888:

```bash
uv run python -m examples.basic.stack_cubes_gnp -b g --cpu --unity-port 8888
```

The renderer connects to the Python service; `--no-client` disables that service
for examples that provide the flag. Physics runs in the selected simulation
backend. Unity supplies the separate rendered view.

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

