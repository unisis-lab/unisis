# Declarative Task Validation & Safety Rules

Validate the `unisis.validation/v1` bundle schema statically before starting physics:

```sh
uv run unisis scene validate examples/validation/lift_safety_bundle.yaml
```

Run three physical episodes (`safe_lift`, `unsafe_tilt`, `timeout_low_lift`) with reset-time position randomization on MuJoCo or Genesis:

```sh
uv run python -m examples.validation.validate_safety_rules -b m
uv run python -m examples.validation.validate_safety_rules -b g
```

Newton dynamic-body pose reset/sync for validation bundles is not yet implemented (`-b n` is rejected explicitly).

The script checks that `sim.reset_scene()` samples a new initial `(x, y)` coordinate for `cup_target`, and that `ValidationEngine.evaluate_trajectory(...)` classifies staged success (`success_hold`), tilt safety violation (`unsafe`), and insufficient lift (`timeout`).
