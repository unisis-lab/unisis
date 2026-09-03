"""Gesture-triggered Cartesian grasp primitive for the Genesis Franka demo."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class GraspPhase(str, Enum):
    IDLE = "idle"
    APPROACH = "approach"
    DESCEND = "descend"
    CLOSE = "close"
    LIFT = "lift"


@dataclass(frozen=True)
class GraspableObject:
    identifier: str
    position: np.ndarray


@dataclass(frozen=True)
class PrimitiveCommand:
    phase: GraspPhase
    position: np.ndarray
    gripper_width: float
    rotation_wxyz: np.ndarray | None = None


def pinch_ratio(points: np.ndarray) -> float | None:
    """Thumb-index separation normalized by the measured palm width."""
    hand = np.asarray(points, dtype=float)
    if hand.shape != (21, 3) or not np.all(np.isfinite(hand)):
        return None
    palm_width = float(np.linalg.norm(hand[5] - hand[17]))
    return None if palm_width < 1e-6 else float(np.linalg.norm(hand[4] - hand[8]) / palm_width)


def index_flexion_degrees(points: np.ndarray) -> float | None:
    """Return the index PIP angle; a straight resting finger is near 180 degrees."""
    hand = np.asarray(points, dtype=float)
    if hand.shape != (21, 3) or not np.all(np.isfinite(hand)):
        return None
    toward_mcp = hand[5] - hand[6]
    toward_tip = hand[8] - hand[6]
    denominator = float(np.linalg.norm(toward_mcp) * np.linalg.norm(toward_tip))
    if denominator < 1e-8:
        return None
    cosine = float(np.clip(np.dot(toward_mcp, toward_tip) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


class PinchTrigger:
    """Debounced one-shot thumb-index closure trigger with rearm hysteresis."""

    def __init__(
        self,
        required_frames: int = 4,
        close_ratio: float = 0.60,
        open_ratio: float = 1.05,
        required_open_frames: int = 4,
        maximum_index_flexion_degrees: float = 155.0,
    ) -> None:
        self.required_frames = int(required_frames)
        self.close_ratio = float(close_ratio)
        self.open_ratio = float(open_ratio)
        self.required_open_frames = int(required_open_frames)
        self.maximum_index_flexion_degrees = float(maximum_index_flexion_degrees)
        self._closed_frames = 0
        self._open_frames = 0
        self._latched = False
        self._opened = False
        # A stream may begin with the thumb naturally beside the index finger.
        # Do not interpret that static initial pose as a closing transition.
        self._ready_for_close = False

    def update(self, points: np.ndarray) -> bool:
        ratio = pinch_ratio(points)
        index_flexion = index_flexion_degrees(points)
        if ratio is None or index_flexion is None:
            self._closed_frames = 0
            self._open_frames = 0
            return False
        if self._latched:
            if ratio >= self.open_ratio:
                self._open_frames += 1
                if self._open_frames >= self.required_open_frames:
                    self._latched = False
                    self._ready_for_close = True
                    self._closed_frames = 0
                    self._open_frames = 0
                    self._opened = True
            else:
                self._open_frames = 0
            return False
        if not self._ready_for_close:
            if ratio >= self.open_ratio:
                self._open_frames += 1
                if self._open_frames >= self.required_open_frames:
                    self._ready_for_close = True
                    self._open_frames = 0
            else:
                self._open_frames = 0
            self._closed_frames = 0
            return False
        # A low thumb-index distance alone is common when an open, straight
        # hand is viewed obliquely.  An intentional pinch also flexes the index
        # finger, which rejects that recurring false-positive pose.
        if ratio <= self.close_ratio and index_flexion <= self.maximum_index_flexion_degrees:
            self._closed_frames += 1
            if self._closed_frames >= self.required_frames:
                self._latched = True
                self._ready_for_close = False
                self._closed_frames = 0
                self._open_frames = 0
                return True
        else:
            self._closed_frames = 0
        return False

    def consume_open_event(self) -> bool:
        """Return one event when a previously pinched hand clearly opens."""
        opened = self._opened
        self._opened = False
        return opened


class HoldingReleaseGate:
    """Require a post-grasp closed confirmation before accepting an open gesture.

    The autonomous planner runs for several seconds without consuming camera
    packets. Its first post-plan hand frame can be a large landmark spike, so
    an open-looking frame is never allowed to release a newly grasped object
    until the still-pinched hand has first been observed again.
    """

    def __init__(
        self,
        *,
        close_ratio: float = 0.95,
        open_ratio: float = 1.35,
        required_closed_frames: int = 3,
        required_open_frames: int = 6,
    ) -> None:
        self.close_ratio = float(close_ratio)
        self.open_ratio = float(open_ratio)
        self.required_closed_frames = int(required_closed_frames)
        self.required_open_frames = int(required_open_frames)
        self.reset()

    @property
    def armed(self) -> bool:
        return self._armed

    def reset(self) -> None:
        self._armed = False
        self._closed_frames = 0
        self._open_frames = 0

    def update(self, points: np.ndarray) -> bool:
        ratio = pinch_ratio(points)
        if ratio is None:
            self._closed_frames = 0
            self._open_frames = 0
            return False
        if not self._armed:
            if ratio <= self.close_ratio:
                self._closed_frames += 1
                if self._closed_frames >= self.required_closed_frames:
                    self._armed = True
                    self._open_frames = 0
            else:
                self._closed_frames = 0
            return False
        if ratio >= self.open_ratio:
            self._open_frames += 1
            if self._open_frames >= self.required_open_frames:
                self._open_frames = 0
                return True
        else:
            self._open_frames = 0
        return False


def select_nearest_graspable(
    tcp_position: np.ndarray,
    objects: list[GraspableObject],
    max_distance: float = 0.26,
    workspace_low: tuple[float, float, float] = (0.20, -0.42, 0.08),
    workspace_high: tuple[float, float, float] = (0.72, 0.42, 0.68),
    max_planar_radius: float = 0.68,
) -> GraspableObject | None:
    """Choose the closest configured object whose grasp targets are reachable."""
    tcp = np.asarray(tcp_position, dtype=float)
    if tcp.shape != (3,) or not np.all(np.isfinite(tcp)):
        return None
    low = np.asarray(workspace_low, dtype=float)
    high = np.asarray(workspace_high, dtype=float)
    candidates: list[tuple[float, GraspableObject]] = []
    for item in objects:
        position = np.asarray(item.position, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            continue
        if float(np.linalg.norm(position[:2])) > max_planar_radius:
            continue
        approach = position + np.array([0.0, 0.0, GraspPrimitive.approach_height])
        descend = position + np.array([0.0, 0.0, GraspPrimitive.grasp_height])
        if not (np.all(approach >= low) and np.all(approach <= high)):
            continue
        if not (np.all(descend >= low) and np.all(descend <= high)):
            continue
        candidates.append((float(np.linalg.norm(position - tcp)), item))
    if not candidates:
        return None
    distance, selected = min(candidates, key=lambda entry: entry[0])
    return selected if distance <= max_distance else None


class GraspPrimitive:
    """Safe segmented approach/down/close/lift sequence for tabletop cubes."""

    approach_height = 0.14
    grasp_height = 0.015
    lift_height = 0.23
    close_duration_s = 1.50
    approach_tolerance = 0.025
    grasp_planar_tolerance = 0.008
    grasp_vertical_tolerance = 0.012
    lift_tolerance = 0.025
    motion_timeout_s = 12.0

    def __init__(self, controlled_link_to_tcp_m: float = 0.0) -> None:
        self.phase = GraspPhase.IDLE
        self._object: GraspableObject | None = None
        self._phase_started: float | None = None
        self.last_abort_reason: str | None = None
        self.controlled_link_to_tcp_m = float(controlled_link_to_tcp_m)
        self.holding = False
        self._approach_position: np.ndarray | None = None
        self._grasp_position: np.ndarray | None = None
        self._lift_position: np.ndarray | None = None
        self._rotation_wxyz: np.ndarray | None = None
        self._open_width = 0.080
        self._close_width = 0.0

    @property
    def active(self) -> bool:
        return self.phase is not GraspPhase.IDLE

    def start(self, object_: GraspableObject) -> None:
        self._object = object_
        position = np.asarray(object_.position, dtype=float)
        offset = self.controlled_link_to_tcp_m
        self._approach_position = position + np.array([0.0, 0.0, self.approach_height + offset])
        self._grasp_position = position + np.array([0.0, 0.0, self.grasp_height + offset])
        self._lift_position = position + np.array([0.0, 0.0, self.lift_height + offset])
        self._rotation_wxyz = None
        self._open_width = 0.080
        self._close_width = 0.0
        self.phase = GraspPhase.APPROACH
        self._phase_started = None
        self.last_abort_reason = None
        self.holding = False

    def start_plan(self, plan) -> None:
        self._object = GraspableObject(str(plan.identifier), np.asarray(plan.grasp_center_position, dtype=float).copy())
        self._approach_position = np.asarray(plan.approach_position, dtype=float).copy()
        self._grasp_position = np.asarray(plan.grasp_position, dtype=float).copy()
        self._lift_position = np.asarray(plan.lift_position, dtype=float).copy()
        self._rotation_wxyz = np.asarray(plan.rotation_wxyz, dtype=float).copy()
        self._open_width = float(plan.open_width)
        self._close_width = float(plan.close_width)
        self.phase = GraspPhase.APPROACH
        self._phase_started = None
        self.last_abort_reason = None
        self.holding = False

    def release(self) -> None:
        self.holding = False

    def cancel(self, reason: str = "manual_release") -> None:
        """Immediately relinquish all atomic-action and held-object ownership."""
        self.holding = False
        self._abort(reason)

    def holding_command(self) -> PrimitiveCommand | None:
        """Keep the completed autonomous lift pose latched until release."""
        if not self.holding or self._lift_position is None:
            return None
        return self._command(GraspPhase.LIFT, self._lift_position, self._close_width)

    def _reached(self, tcp: np.ndarray, target: np.ndarray, phase: GraspPhase) -> bool:
        error = np.asarray(tcp, dtype=float) - np.asarray(target, dtype=float)
        if phase is GraspPhase.DESCEND:
            return (
                float(np.linalg.norm(error[:2])) <= self.grasp_planar_tolerance
                and abs(float(error[2])) <= self.grasp_vertical_tolerance
            )
        tolerance = self.lift_tolerance if phase is GraspPhase.LIFT else self.approach_tolerance
        return float(np.linalg.norm(error)) <= tolerance

    def _abort(self, reason: str) -> None:
        self.last_abort_reason = reason
        self.phase = GraspPhase.IDLE
        self._object = None
        self._phase_started = None

    def _command(self, phase: GraspPhase, position: np.ndarray, width: float) -> PrimitiveCommand:
        rotation = None if self._rotation_wxyz is None else self._rotation_wxyz.copy()
        return PrimitiveCommand(phase, np.asarray(position, dtype=float).copy(), float(width), rotation)

    def command(self, now: float, tcp_position: np.ndarray) -> PrimitiveCommand | None:
        if self.phase is GraspPhase.IDLE or self._object is None:
            return None
        if self._phase_started is None:
            self._phase_started = now
        if self.phase in (GraspPhase.APPROACH, GraspPhase.DESCEND, GraspPhase.LIFT):
            if now - self._phase_started > self.motion_timeout_s:
                phase = self.phase.value
                self._abort(f"{phase}_timeout")
                return None
        tcp = np.asarray(tcp_position, dtype=float)
        assert self._approach_position is not None and self._grasp_position is not None and self._lift_position is not None
        if self.phase is GraspPhase.APPROACH:
            target = self._approach_position
            if self._reached(tcp, target, GraspPhase.APPROACH):
                self.phase = GraspPhase.DESCEND
                self._phase_started = now
                return self._command(GraspPhase.DESCEND, self._grasp_position, self._open_width)
            return self._command(GraspPhase.APPROACH, target, self._open_width)
        if self.phase is GraspPhase.DESCEND:
            target = self._grasp_position
            if self._reached(tcp, target, GraspPhase.DESCEND):
                self.phase = GraspPhase.CLOSE
                self._phase_started = now
                return self._command(GraspPhase.CLOSE, target, self._close_width)
            return self._command(GraspPhase.DESCEND, target, self._open_width)
        if self.phase is GraspPhase.CLOSE:
            target = self._grasp_position
            if now - self._phase_started >= self.close_duration_s:
                self.phase = GraspPhase.LIFT
                self._phase_started = now
                return self._command(GraspPhase.LIFT, self._lift_position, self._close_width)
            return self._command(GraspPhase.CLOSE, target, self._close_width)
        target = self._lift_position
        if self._reached(tcp, target, GraspPhase.LIFT):
            self.phase = GraspPhase.IDLE
            self._object = None
            self._phase_started = None
            self.holding = True
            return None
        return self._command(GraspPhase.LIFT, target, self._close_width)
