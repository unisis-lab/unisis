# Differential Simulation Test Scenes

This directory contains manual tuning and comparison scenes for checking how the
same tube/rack setup behaves across simulation backends.

These scripts are intentionally small and direct. They are not synthesis API
examples and are not meant to be run as automated tests.

- `raw_newton_tube_scene.py`: raw Newton scene for tuning contact, mass, solver,
  and mesh collision behavior without Unisis in the loop.
- `raw_mujoco_tube_scene.py`: raw MuJoCo scene for comparing the same assets and
  validating whether instability comes from mesh collision or engine settings.
- `unisis_newton_tube_scene.py`: minimal Unisis + Newton scene for checking the
  Unisis integration layer after raw Newton behavior is understood.


## Genesis state/checkpoint verification

These two diagnostics verify state restoration with assertions. Both pass on
Genesis 1.4.3 (CPU, headless):

- `genesis_checkpoint_g.py`: save a trajectory checkpoint, advance, then restore
  the existing scene's pose and recorded step index without replacing entity bindings.
- `genesis_backend_state_g.py`: reset to the registered initial state, then capture
  and restore an in-memory physics snapshot and its Unisis step count.

```bash
uv run python -m examples.diagnostics.backends.genesis_checkpoint_g --cpu
uv run python -m examples.diagnostics.backends.genesis_backend_state_g --cpu
```

Checkpoints use the Genesis `.gstraj` format and require the same scene layout.
The checkpoint step index is the maximum recorded physics step across environments;
`sync_step_count=False` preserves the caller's Unisis counter. An in-memory snapshot
records the Unisis counter directly. See [coverage results](../../VALIDATION.md).
