"""
Kinova action safety processor.

Limits per-step joint velocity, (optionally) acceleration, and position range
of actions produced by a policy before they reach the hardware.  Applied AFTER
unnormalization — i.e. the action dict is already in physical units (degrees /
gripper %).

Why here and not inside the LeRobot postprocessor pipeline?
  The postprocessor pipeline deals with tensors; safety limits are meaningful
  only in physical units (degrees), which are only available after
  unnormalization.  Placing the guard here, on the dict, is the correct layer.

Usage:
    from lerobot.robots.kinova.kinova_safety_processor import KinovaActionSafetyProcessor

    safety = KinovaActionSafetyProcessor(
        max_vel_deg_per_step={"joint_1": 1.67, ..., "gripper": 1.0},
        max_accel_deg_per_step={"joint_1": 6.67, ..., "gripper": 4.0},  # optional
        pos_limits={"joint_1": (205.0, 154.0), ..., "gripper": (0.0, 100.0)},  # optional
    )
    safety.reset()  # once per episode
    ...
    # In the inference loop, after unnormalization:
    safe_action = safety.action(robot_action)
"""

from __future__ import annotations

from typing import Any

from lerobot.processor.pipeline import RobotActionProcessorStep


def _shortest_delta(new_pos: float, prev_pos: float) -> float:
    """Shortest-path angular difference in degrees, handles 0/360 wraparound."""
    delta = (new_pos - prev_pos) % 360.0
    if delta > 180.0:
        delta -= 360.0
    return delta


def _normalize_angle(angle: float) -> float:
    """Normalize angle to [0, 360)."""
    return angle % 360.0


def _clamp_position(pos: float, lo: float, hi: float, is_gripper: bool = False) -> float:
    """
    Clamp pos to the valid range defined by [lo, hi].

    For grippers and linear ranges (lo <= hi): simple min/max clamp.
    For wraparound joints (lo > hi): the valid arc is [lo, 360) ∪ [0, hi].
    If pos falls in the gap (hi, lo), it is clamped to the nearer boundary.

    Examples (lo=205, hi=154 — wraparound):
        pos=180 → 205  (25° from lo, 26° from hi → lo is nearer)
        pos=160 → 154  ( 6° from hi, 45° from lo → hi is nearer)
        pos=300 → 300  (valid, inside [205, 360))
        pos= 50 →  50  (valid, inside [0, 154])
    """
    if is_gripper or lo <= hi:
        return max(lo, min(hi, pos))
    # Wraparound: gap is the open arc (hi, lo) going in the positive direction
    if hi < pos < lo:
        dist_to_hi = pos - hi
        dist_to_lo = lo - pos
        return hi if dist_to_hi <= dist_to_lo else lo
    return pos


def _base_motor_name(key: str) -> str:
    """
    Extract the base motor name from a robot-action dict key.

    Examples:
        "left_joint_1.pos"  → "joint_1"
        "right_gripper.pos" → "gripper"
        "joint_3.pos"       → "joint_3"
    """
    name = key.removesuffix(".pos")
    for prefix in ("left_", "right_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


class KinovaActionSafetyProcessor(RobotActionProcessorStep):
    """
    Velocity, acceleration, and position safety limiter for Kinova arms.

    Works with both single-arm (joint_N.pos) and bimanual (left_/right_ prefix)
    action dicts.  Operates in physical units after unnormalization.

    The processor is stateful: call reset() at the start of every episode.

    Args:
        max_vel_deg_per_step:
            Maximum allowed position change per control step, keyed by base
            motor name (e.g. "joint_1": 1.67 applies to both left_joint_1 and
            right_joint_1).  Gripper values are in %/step.
        max_accel_deg_per_step:
            Maximum allowed velocity change per step (deg/step²).  Optional.
        pos_limits:
            Hard position bounds as (lo, hi) per base motor name.
            For wraparound joints use lo > hi (e.g. (205.0, 154.0) means the
            valid arc is [205°, 360°) ∪ [0°, 154°]).
            Tip: read these directly from your normalization_stats YAML.

    Frequency conversion:
        max_vel_deg_per_step  = max_vel_deg_per_s  / control_freq
        max_accel_deg_per_step = max_accel_deg_per_s2 / control_freq**2
    """

    def __init__(
        self,
        max_vel_deg_per_step: dict[str, float] = {},
        max_accel_deg_per_step: dict[str, float] | None = None,
        pos_limits: dict[str, tuple[float, float]] | None = None,
    ):
        self.max_vel_deg_per_step = max_vel_deg_per_step
        self.max_accel_deg_per_step = max_accel_deg_per_step
        self.pos_limits = pos_limits or {}

        self._prev_action: dict[str, float] | None = None
        self._prev_vel: dict[str, float] = {}

    # ------------------------------------------------------------------
    # ProcessorStep interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear state. Call once at the start of each episode."""
        self._prev_action = None
        self._prev_vel = {}

    def transform_features(self, features: dict) -> dict:
        return features

    def get_config(self) -> dict[str, Any]:
        return {
            "max_vel_deg_per_step": self.max_vel_deg_per_step,
            "max_accel_deg_per_step": self.max_accel_deg_per_step,
            "pos_limits": self.pos_limits,
        }

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def _apply_pos_limits(self, action: dict[str, float]) -> dict[str, float]:
        if not self.pos_limits:
            return action
        result = dict(action)
        for key, pos in action.items():
            base = _base_motor_name(key)
            if base in self.pos_limits:
                lo, hi = self.pos_limits[base]
                result[key] = _clamp_position(pos, lo, hi, is_gripper=(base == "gripper"))
        return result

    def action(self, action: dict[str, float]) -> dict[str, float]:
        """
        Apply velocity, acceleration, and position limits.

        On the first call (no previous action), velocity/acceleration limits are
        skipped but position limits are still enforced.
        """
        if self._prev_action is None:
            safe_action = self._apply_pos_limits(dict(action))
            self._prev_action = dict(safe_action)
            return safe_action

        safe_action = dict(action)
        new_vel: dict[str, float] = {}

        for key, new_pos in action.items():
            base = _base_motor_name(key)
            prev_pos = self._prev_action.get(key)
            if prev_pos is None:
                new_vel[base] = 0.0
                continue

            is_gripper = (base == "gripper")

            if base in self.max_vel_deg_per_step:
                max_v = self.max_vel_deg_per_step[base]
                delta = new_pos - prev_pos if is_gripper else _shortest_delta(new_pos, prev_pos)
                delta_clamped = max(-max_v, min(max_v, delta))

                if self.max_accel_deg_per_step and base in self.max_accel_deg_per_step:
                    max_a = self.max_accel_deg_per_step[base]
                    prev_v = self._prev_vel.get(base, 0.0)
                    accel_clamped = max(-max_a, min(max_a, delta_clamped - prev_v))
                    delta_clamped = max(-max_v, min(max_v, prev_v + accel_clamped))

                new_vel[base] = delta_clamped
                safe_action[key] = (
                    prev_pos + delta_clamped
                    if is_gripper
                    else _normalize_angle(prev_pos + delta_clamped)
                )
            else:
                new_vel[base] = (
                    new_pos - prev_pos if is_gripper else _shortest_delta(new_pos, prev_pos)
                )

        safe_action = self._apply_pos_limits(safe_action)
        self._prev_action = dict(safe_action)
        self._prev_vel = new_vel
        return safe_action
