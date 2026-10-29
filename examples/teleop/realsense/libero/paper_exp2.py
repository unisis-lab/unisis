"""Paper Exp2 ablation trial helpers (separate root from Exp1)."""

from __future__ import annotations

from pathlib import Path

from paper_exp1 import PaperTrial, resolve_timeout_s


def default_exp2_root(project_root: Path) -> Path:
    return project_root / "Paper" / "exp2_ablation"


def ablation_condition_name(*, stage: bool, recovery: bool, adaptive: bool) -> str:
    """One closed switch at a time, or full."""
    offs = []
    if not stage:
        offs.append("no_stage")
    if not recovery:
        offs.append("no_recovery")
    if not adaptive:
        offs.append("no_adaptive")
    if not offs:
        return "full"
    if len(offs) == 1:
        return offs[0]
    return "+".join(offs)


def make_exp2_trial(
    *,
    project_root: Path,
    scene: str,
    operator: str,
    stage: bool,
    recovery: bool,
    adaptive: bool,
    timeout_s: float | None = None,
) -> PaperTrial:
    condition = ablation_condition_name(
        stage=stage, recovery=recovery, adaptive=adaptive
    )
    return PaperTrial(
        root=default_exp2_root(project_root),
        scene=scene,
        method=f"ablation_{condition}",
        operator=operator,
        timeout_s=resolve_timeout_s(timeout_s),
        log_prefix="paper-exp2",
        extra={
            "condition": condition,
            "stage_on": int(bool(stage)),
            "recovery_on": int(bool(recovery)),
            "adaptive_on": int(bool(adaptive)),
        },
    )
