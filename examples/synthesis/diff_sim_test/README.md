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

