# Rendering and scene cameras

[Back to README](../README.md)

## UnisisRender

[UnisisRender](https://github.com/unisis-lab/unisis-render) is an optional,
standalone Unity application for rendering and interactive control.

### Connect locally

1. **Install UnisisRender** by following its README. Choose the build for your
   platform and keep `connections.yaml` beside the application.

2. **Start the simulation.** From the Unisis repository root, run:

   ```bash
   uv run python -m examples.robot.franka.ik -b g --cpu --client --steps 0
   ```

   `--client` enables synchronization with UnisisRender. Stop any simulation
   already using the same port before starting another one.

3. **Configure the connection.** In UnisisRender's `connections.yaml`, set the
   connection's `host` to `127.0.0.1` and `port` to `9888`. These match the defaults
   in `unisis/config.yaml`.

4. **Open UnisisRender.** Restart it if it was running when you edited
   `connections.yaml`. Once the scene loads, press `p` to focus on the arm.
   To stop the simulation, press `Ctrl+C` in the terminal.

`-v` enables the physics backend's native viewer independently of `--client`.

### Connect from another machine

On the simulation machine, set `service.host` in `unisis/config.yaml` to its
network IP address. Set `service.mesh_url_host` to an address that the renderer
can reach. In UnisisRender's `connections.yaml`, use that machine's address for
the connection's `host` and match its `service.port`.

The renderer must be able to reach both the synchronization port and the mesh
HTTP port. The repository configuration uses `9888` and `9889`, respectively.
Restart the simulation and UnisisRender after changing their configurations.

### Adjust the rendered scene

If the robot intersects the room floor, adjust the connection's `scene_offset`
in `connections.yaml`. This offset uses Unity coordinates, where Y points up,
and affects only the rendered scene. The README preview uses `[0, 0.2, 0]`.

Custom integrations are maintained in the separate
[UnisisRender](https://github.com/unisis-lab/unisis-render) repository.

## Camera output

`sim.get_sensor_output(handle_id)` reads from the physics backend by default.
To read images from UnisisRender, pass `source=FrameSource.UNITY`. Invalid sources
raise an error. RGB arrays have shape `(height, width, 3)`, with the first pixel
at the top left.

Unity capture requires a connected renderer that supports the `scene_ready`
response field. Python retries `scene_assets_not_ready` responses within the
request timeout and rejects clients that do not confirm readiness. Live scene
synchronization does not require this capture response.

`sim.get_sensor_output_async(handle_id)` fetches Unity images on a background
thread. Physics camera reads run on the simulation thread.
`sim.get_sensor(handle_id)` returns the sensor's named registration fields;
unknown or closed handles raise `KeyError`.

For supported combinations, see the
[backend and renderer table](../examples/README.md#backend-and-renderer-support).
The [multi-camera example](../examples/sensors/camera/) captures two fixed views
and a wrist view using Genesis.

When an agent captures multiple views, it can change the camera's pose. The
requested resolution, field of view, and GUI settings must match those used to
create the camera.

## Newton scene cameras

Install Newton with `uv sync --extra newton`. Scene cameras render on the
simulation device without an OpenGL viewer or UnisisRender:

```python
from unisis import Unisis
from unisis.engine.config import Device

sim = Unisis(backend="newton", device=Device.CPU, service=None)
sim.initialize()
try:
    sim.add_entity({"id": "box", "type": "box", "size": [0.5, 0.5, 0.5],
                    "position": [0, 0, 0.5]})
    sim.create_scene(auto_build=False, show_viewer=False, enable_unity_sync=False)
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
the vertical field of view in degrees. RGB uses `uint8`; optional depth uses
`float32` with shape `(height, width)` and measures distance along the camera's
forward axis in meters. Background and far-clipped pixels have depth `far` and
black RGB. Without `depth` in `output`, the depth field is `None`.

The first read may take longer while Warp kernels compile. `GUI=True` opens
image previews when a display is available, independently of `show_viewer`.
Closing the scene releases camera buffers and closes preview windows. Newton
does not yet support cameras attached to entities.

## Mesh colors and textures

Mesh assets retain authored base colors and textures. Newton scene cameras use
neutral white for textured meshes without an authored base-color factor and add
an opaque alpha channel to RGB textures. Existing RGBA textures are preserved.

`surface_color: [r, g, b]` replaces imported mesh colors and textures on Genesis
and Newton. Lighting and shading differ between renderers.
