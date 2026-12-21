"""Closed-loop observation, decision, action, and feedback orchestration."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from examples.teleop.agentic.ai.actions import ACTION_DESCRIPTIONS, to_teleop_action
from examples.teleop.agentic.ai.observation import SceneObserver
from examples.teleop.agentic.teleop import TeleopController
from unisis.teleop.contracts import (
    Decision,
    DecisionBackend,
    DecisionRequest,
    StepFeedback,
)


@dataclass(frozen=True, slots=True)
class AgenticRunResult:
    """Execution outcome, not an assessment of whether the task was achieved."""

    status: Literal["decision_limit", "stopped", "model_error"]
    decisions: int
    inference_failures: int

    @property
    def exit_code(self) -> int:
        return 2 if self.status == "model_error" else 0


class AgenticTeleopRunner:
    """Let a decision backend control one robot through the fixed teleop API."""

    def __init__(
        self,
        env: Any,
        adapter: Any,
        backend: DecisionBackend,
        *,
        task: str,
        step_ms: float = 100.0,
        trace_path: Path | None = None,
        headless: bool = False,
    ) -> None:
        self.env = env
        self.backend = backend
        self.task = task.strip()
        self.step_ms = float(step_ms)
        self.trace_path = trace_path
        self.headless = headless
        self.running = True
        if not self.task:
            raise ValueError("Task must not be empty.")
        if not np.isfinite(self.step_ms) or self.step_ms <= 0:
            raise ValueError("Decision step duration must be finite and positive.")
        if not headless:
            scene = env.sim.get_scene()
            viewer = getattr(scene, "viewer", None)
            if viewer is None:
                raise RuntimeError(
                    "The Genesis viewer is required for interactive AI teleop; "
                    "use headless=True for a bounded run without a viewer."
                )
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            viewer.register_keybinds(
                Keybind(
                    "agentic_teleop_quit",
                    Key.ESCAPE,
                    KeyAction.PRESS,
                    callback=self.stop,
                )
            )
        self.observer = SceneObserver(env, adapter)
        self.controller = TeleopController(adapter)
        self.feedback: StepFeedback | None = None

    def _backend_metadata(self) -> dict[str, Any]:
        identity: dict[str, Any] = {"type": type(self.backend).__name__}
        metadata = getattr(self.backend, "metadata", None)
        if callable(metadata):
            public = metadata()
            # Never serialize a backend's config or arbitrary credential fields.
            identity.update(
                {
                    key: public[key]
                    for key in (
                        "type",
                        "model",
                        "base_url",
                        "profile",
                        "planner",
                        "selector",
                        "current_subtask",
                        "plan_index",
                    )
                    if key in public
                }
            )
        return identity

    def stop(self) -> None:
        self.running = False

    def _write_trace(self, record: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _finish(
        self,
        status: Literal["decision_limit", "stopped", "model_error"],
        decisions: int,
        inference_failures: int,
    ) -> AgenticRunResult:
        result = AgenticRunResult(status, decisions, inference_failures)
        self._write_trace(
            {
                "event": "run_end",
                "backend": self._backend_metadata(),
                "result": asdict(result),
            }
        )
        print(
            f"[ai teleop] ended status={result.status} "
            f"decisions={result.decisions} model_errors={result.inference_failures}; "
            "task outcome is not evaluated.",
            flush=True,
        )
        return result

    def run(self, *, max_decisions: int) -> AgenticRunResult:
        if max_decisions <= 0:
            raise ValueError("max_decisions must be positive.")
        inference_failures = 0
        total_inference_failures = 0
        decisions = 0
        if self.headless:
            print(
                f"[ai teleop] Headless run, at most {max_decisions} decisions.",
                flush=True,
            )
        else:
            print("[ai teleop] Press Esc in the Genesis viewer to stop.", flush=True)
        for index in range(1, max_decisions + 1):
            if not self.running:
                break
            started = time.monotonic()
            observation = self.observer.collect()
            request = DecisionRequest(
                task=self.task,
                observation=observation,
                actions=ACTION_DESCRIPTIONS,
                previous_feedback=self.feedback,
            )
            decision: Decision | None = None
            action_id = "hold"
            failure_reason = None
            inference_started = time.monotonic()
            try:
                decision = self.backend.decide(request)
                if decision.action_id not in request.actions:
                    raise ValueError(
                        f"Model selected unknown action {decision.action_id!r}"
                    )
                action_id = decision.action_id
                inference_failures = 0
            except Exception as exc:
                inference_failures += 1
                total_inference_failures += 1
                failure_reason = f"Model decision failed: {exc}"
            inference_ms = (time.monotonic() - inference_started) * 1000.0

            if not self.running:
                break

            accepted = failure_reason is None
            control_ms = 0.0
            if accepted:
                control_started = time.monotonic()
                try:
                    result = self.controller.apply(to_teleop_action(action_id))
                    accepted = result.translation_applied
                    failure_reason = result.reason
                except Exception as exc:
                    accepted = False
                    failure_reason = f"Action failed: {exc}"
                control_ms = (time.monotonic() - control_started) * 1000.0

            simulation_started = time.monotonic()
            self.env.step(self.step_ms)
            simulation_ms = (time.monotonic() - simulation_started) * 1000.0
            after = self.observer.collect()
            step_wall_ms = (time.monotonic() - started) * 1000.0
            actual_delta = np.asarray(after.end_effector_position) - np.asarray(
                observation.end_effector_position
            )
            self.feedback = StepFeedback(
                action_id=action_id,
                accepted=accepted,
                actual_delta_xyz=tuple(float(value) for value in actual_delta),
                reason=failure_reason,
            )
            self._write_trace(
                {
                    "backend": self._backend_metadata(),
                    "decision_index": index,
                    # The original goal remains here even when a combined
                    # backend sends its current subtask to the action selector.
                    "request": asdict(request),
                    "decision": asdict(decision) if decision is not None else None,
                    "feedback": asdict(self.feedback),
                    "observation_after": asdict(after),
                    "inference_ms": round(inference_ms, 2),
                    "control_ms": round(control_ms, 2),
                    "simulation_ms": round(simulation_ms, 2),
                    "step_wall_ms": round(step_wall_ms, 2),
                }
            )
            decisions += 1
            status = "ok" if accepted else failure_reason
            print(
                f"[ai teleop] {index}/{max_decisions} action={action_id} "
                f"ee={after.end_effector_position} status={status}",
                flush=True,
            )
            if decision is not None and decision.reason:
                print(f"[ai teleop] reason: {decision.reason}", flush=True)
            if decision is not None and decision.probabilities:
                probabilities = " ".join(
                    f"{name}={decision.probabilities[name]:.2%}"
                    if name in decision.probabilities
                    else f"{name}=n/a"
                    for name in request.actions
                )
                print(f"[ai teleop] probabilities: {probabilities}", flush=True)
            if inference_failures >= 3:
                print("[ai teleop] Stopping after 3 model errors.", flush=True)
                return self._finish("model_error", decisions, total_inference_failures)
            remaining = self.step_ms / 1000.0 - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
        status = "decision_limit" if self.running else "stopped"
        return self._finish(status, decisions, total_inference_failures)
