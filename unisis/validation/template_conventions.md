# Bundle authoring conventions

- **Paths**: `scene.entities[].file` uses paths relative to the bundle YAML directory (e.g. `../assets/foo.glb`).
- **Robot**: Franka presets use `type: mjcf`, `file_preset: franka`, `use_fixed_base: true`.
- **Ontology** (optional but recommended for agents): `task.ontology_tags` uses ids from `unisis.validation.ontology`.
- **Intent**: `task.task_definition` is a short natural-language line so catalog filters can deduplicate.
- **Provenance**: `task.subtemplate_id` references a file under `unisis/validation/subtemplates/`.

See `reference_default_template.yaml` for a structural skeleton.
