"""Closed-loop observation, decision, action, and feedback orchestration."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from genesis.vis.keybindings import Key, KeyAction, Keybind

from examples.teleop.agentic.ai.actions import ACTION_DESCRIPTIONS, to_teleop_action
from examples.teleop.agentic.ai.contracts import (
    Decision,
    DecisionBackend,
    DecisionRequest,
    StepFeedback,
)
from examples.teleop.agentic.ai.observation import SceneObserver
from examples.teleop.agentic.teleop import TeleopController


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
    ) -> None:
        self.env = env
        self.backend = backend
        self.task = task.strip()
        self.step_ms = float(step_ms)
        self.trace_path = trace_path
        if not self.task:
            raise ValueError("Task must not be empty.")
        if not np.isfinite(self.step_ms) or self.step_ms <= 0:
            raise ValueError("Decision step duration must be finite and positive.")
        self.observer = SceneObserver(env, adapter)
        self.controller = TeleopController(adapter)
        self.feedback: StepFeedback | None = None
        self.running = True
        scene = env.sim.get_scene()
        viewer = getattr(scene, "viewer", None)
        if viewer is None:
            raise RuntimeError("The Genesis viewer is required for AI teleop.")
        viewer.register_keybinds(
            Keybind(
                "agentic_teleop_quit", Key.ESCAPE, KeyAction.PRESS, callback=self.stop
            )
        )

    def stop(self) -> None:
        self.running = False

    def _write_trace(self, record: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self, *, max_decisions: int) -> None:
        if max_decisions <= 0:
            raise ValueError("max_decisions must be positive.")
        inference_failures = 0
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
                failure_reason = f"Model decision failed: {exc}"
            inference_ms = (time.monotonic() - inference_started) * 1000.0

            if not self.running:
                break

            accepted = failure_reason is None
            if accepted:
                try:
                    result = self.controller.apply(to_teleop_action(action_id))
                    accepted = result.translation_applied
                    failure_reason = result.reason
                except Exception as exc:
                    accepted = False
                    failure_reason = f"Action failed: {exc}"

            self.env.step(self.step_ms)
            after = self.observer.collect()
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
                    "decision_index": index,
                    "request": asdict(request),
                    "decision": asdict(decision) if decision is not None else None,
                    "feedback": asdict(self.feedback),
                    "observation_after": asdict(after),
                    "inference_ms": round(inference_ms, 2),
                }
            )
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
                break
            remaining = self.step_ms / 1000.0 - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
