from __future__ import annotations

from dataclasses import dataclass, field

from .schema import SceneSpec, TaskSpec


@dataclass(slots=True)
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def verify_generation_bundle(scene: SceneSpec, task: TaskSpec) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    if not scene.name.strip():
        errors.append("Scene name cannot be empty.")
    if not task.name.strip():
        errors.append("Task name cannot be empty.")
    if task.scene_name != scene.name:
        errors.append(
            f"Task references scene '{task.scene_name}', expected '{scene.name}'."
        )

    object_names = {
        str(obj.get("name", "")).strip() for obj in scene.objects if obj.get("name")
    }
    if not object_names:
        warnings.append("Scene does not declare any named objects yet.")

    seen_subtask_ids: set[str] = set()
    for index, subtask in enumerate(task.subtasks, start=1):
        if not subtask.id.strip():
            errors.append(f"Subtask {index} is missing an id.")
        elif subtask.id in seen_subtask_ids:
            errors.append(f"Duplicate subtask id: '{subtask.id}'.")
        else:
            seen_subtask_ids.add(subtask.id)

        if not subtask.title.strip():
            errors.append(f"Subtask '{subtask.id or index}' is missing a title.")

        for object_name in subtask.required_objects:
            if object_names and object_name not in object_names:
                warnings.append(
                    f"Subtask '{subtask.id or index}' references unknown object "
                    f"'{object_name}'."
                )

    if not task.subtasks:
        warnings.append("Task does not contain any subtasks yet.")

    return ValidationResult(
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
    )
