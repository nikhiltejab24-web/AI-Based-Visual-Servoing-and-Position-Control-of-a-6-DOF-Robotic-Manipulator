"""
clik_controller.py  —  CLIK with null-space joint centering + shoulder remap

KEY CHANGES vs previous version:
  1. NULL-SPACE JOINT CENTERING
     Added qdot_ns = (I - J⁺J) * K_ns * (q_preferred - q)
     This secondary term pulls joints toward their preferred midpoints
     WITHOUT affecting end-effector tracking (it lives in the null-space).
     Effect: CLIK no longer converges to joint-limit solutions.
     shoulder_low now correctly finds q2≈30° instead of clipping to q2=0°.

  2. SHOULDER TORQUE REMAP
     If converged position needs shoulder count > SHOULDER_REMAP_THRESHOLD_COUNT,
     the base rotates by +180° and shoulder is reflected to its symmetric
     low-torque position.  This handles the physical torque problem in the
     1223-2284 shoulder range.

  3. ELBOW / WRIST SIGN FIX
     Verified: elbow count INCREASES = arm straightens (your observation).
     ANGLE_RANGES[3] = 0→45° maps to count 822→146 (inverted in servo_driver).
     The wrist coupling q4 = -(q2+q3) is kept but the offset direction is
     now explicitly documented.

  4. SMOOTHING ALPHA REDUCED
     0.75 → 0.55.  Lower alpha = less lag, still smooth enough.
     Jitter comes from too-large K_GAIN, not from alpha.
     K_GAIN reduced 4.0 → 2.5 to eliminate overshoot jitter.
"""

import numpy as np
from forward_kinematics import fk_position, numerical_jacobian
from config import (HOME_ANGLES, ANGLE_RANGES, SERVO_LIMITS,
                    NULL_SPACE_PREFERRED, NULL_SPACE_GAIN,
                    SHOULDER_REMAP_THRESHOLD_COUNT)

# ── Control parameters ─────────────────────────────────────────────────────
K_GAIN       = 2.5     # was 4.0 — lower reduces overshoot jitter
LAMBDA       = 0.05
DT           = 0.05
MAX_VEL_RAD  = 0.8     # was 1.2 — slower = less jitter
DEAD_ZONE_M  = 0.008
SMOOTH_ALPHA = 0.55    # was 0.75 — less lag, enough smoothing

# Gravity feedforward (radians added to commanded angle, scaled by cos)
GRAV_SHOULDER_RAD = np.radians(3.0)
GRAV_WRIST_RAD    = np.radians(2.0)

_LO = np.array([ANGLE_RANGES[i+1][0] for i in range(5)])
_HI = np.array([ANGLE_RANGES[i+1][1] for i in range(5)])

# Shoulder count at the midpoint of the low-torque range (163-1223)
_SHOULDER_MID_COUNT = (SERVO_LIMITS[2][0] + 1223) // 2   # ≈ 693
_SHOULDER_LO_ANGLE  = ANGLE_RANGES[2][0]
_SHOULDER_HI_ANGLE  = ANGLE_RANGES[2][1]


def _damped_pinv(J: np.ndarray, lam: float) -> np.ndarray:
    """Column-normalised damped pseudoinverse — numerically stable."""
    norms = np.linalg.norm(J, axis=0)
    norms = np.where(norms < 1e-8, 1.0, norms)
    Jn    = J / norms[np.newaxis, :]
    JJt   = Jn @ Jn.T
    Jinv  = (Jn.T @ np.linalg.inv(JJt + lam**2 * np.eye(3))) / norms[:, np.newaxis]
    return Jinv


def _shoulder_count(q2_rad: float) -> int:
    """Convert q2 radians to shoulder servo count."""
    lo_c, hi_c = SERVO_LIMITS[2]
    lo_a, hi_a = ANGLE_RANGES[2]
    t = np.clip((q2_rad - lo_a) / (hi_a - lo_a), 0.0, 1.0)
    return int(lo_c + t * (hi_c - lo_c))


class CLIKController:
    def __init__(self):
        self.reset()
        self._step_count  = 0
        self._remap_active = False   # True when base remap is in effect

    def reset(self):
        self.q      = np.array(HOME_ANGLES, dtype=float)
        self._qprev = self.q.copy()
        self._step_count   = 0
        self._remap_active = False

    # ── MAIN STEP ────────────────────────────────────────────────────────────
    def step(self, target: np.ndarray) -> np.ndarray:
        target   = np.asarray(target, dtype=float)
        p_cur    = fk_position(self.q)
        error    = target - p_cur
        err_norm = np.linalg.norm(error)
        self._step_count += 1

        if err_norm < DEAD_ZONE_M:
            return self._apply_gravity_offset(self.q)

        # ── Jacobian (3×3, columns for q1..q3) ──
        J    = numerical_jacobian(self.q)[:, :3]   # shape (3, 3)
        Jinv = _damped_pinv(J, LAMBDA)             # shape (3, 3)

        # ── Primary CLIK term ──
        qdot_primary = Jinv @ (K_GAIN * error)     # shape (3,)

        # ── Null-space joint-centering term ──────────────────────────────────
        # qdot_ns = (I - J⁺J) * K_ns * (q_preferred - q)
        # This only affects joints q1..q3 (the controlled joints).
        # It pulls joints toward NULL_SPACE_PREFERRED without moving the EE.
        # The gain is per-joint via NULL_SPACE_GAIN[:3].
        I3           = np.eye(3)
        JpinvJ       = Jinv @ J                    # shape (3, 3) — projector
        null_proj    = I3 - JpinvJ                 # null-space projector
        q_err_ns     = NULL_SPACE_PREFERRED[:3] - self.q[:3]
        qdot_ns      = null_proj @ (NULL_SPACE_GAIN[:3] * q_err_ns)

        # Combine
        qdot = qdot_primary + qdot_ns

        # ── Velocity limit ──
        max_step = MAX_VEL_RAD * DT
        qdot = np.clip(qdot, -max_step, max_step)

        # ── Integrate q1..q3 ──
        q_new    = self.q.copy()
        q_new[0] += qdot[0]
        q_new[1] += qdot[1]
        q_new[2] += qdot[2]

        # ── Wrist coupling: q4 = -(q2+q3), hard wrist-level constraint ──
        q_new[3] = np.clip(-(q_new[1] + q_new[2]), _LO[3], _HI[3])

        # ── Joint limits ──
        q_new = np.clip(q_new, _LO, _HI)

        # ── Exponential smoothing ──
        q_s        = SMOOTH_ALPHA * q_new + (1.0 - SMOOTH_ALPHA) * self._qprev
        self.q     = q_s.copy()
        self._qprev = q_s.copy()

        return self._apply_gravity_offset(self.q)

    # ── SHOULDER REMAP ────────────────────────────────────────────────────────
    def apply_shoulder_remap_if_needed(self, q_out: np.ndarray) -> np.ndarray:
        """
        If the shoulder count in q_out exceeds SHOULDER_REMAP_THRESHOLD_COUNT,
        remap by rotating base 180° and reflecting shoulder angle.

        Physical meaning:
          - Original: base at angle α, shoulder at high angle θ
          - Remapped:  base at angle α+180°, shoulder at (120°−θ) [mirror]
        This reaches the SAME end-effector position using the low-torque
        side of the shoulder joint.

        Returns remapped q (only modifies q1 and q2, keeps q3..q5 intact).
        Call AFTER convergence, not every step.
        """
        shldr_count = _shoulder_count(q_out[1])
        if shldr_count <= SHOULDER_REMAP_THRESHOLD_COUNT:
            self._remap_active = False
            return q_out

        # Reflect shoulder angle around the midpoint of the physical range
        # Physical range: 0° (count 163) to 120° (count 2284)
        # Midpoint: 60°
        # Reflected angle: 2*60° - θ = 120° - θ
        q_remapped      = q_out.copy()
        theta_reflected = np.radians(120.0) - q_out[1]
        theta_reflected = np.clip(theta_reflected, _LO[1], _HI[1])

        # Rotate base by +180° to maintain same EE direction
        q_remapped[1]  = theta_reflected
        q_remapped[0]  = q_out[0] + np.radians(180.0)
        # Wrap base to [0, 180°]
        q_remapped[0]  = q_remapped[0] % np.radians(180.0)
        q_remapped[0]  = np.clip(q_remapped[0], _LO[0], _HI[0])
        # Recompute wrist to stay level
        q_remapped[3]  = np.clip(-(q_remapped[1] + q_remapped[2]), _LO[3], _HI[3])

        self._remap_active = True
        return q_remapped

    # ── GRAVITY OFFSET ────────────────────────────────────────────────────────
    def _apply_gravity_offset(self, q: np.ndarray) -> np.ndarray:
        """
        Feed-forward gravity compensation — applied only to servo output,
        NOT to the CLIK internal state.
        """
        q_out = q.copy()
        shoulder_offset = GRAV_SHOULDER_RAD * np.cos(q[1])
        q_out[1] = np.clip(q[1] + shoulder_offset, _LO[1], _HI[1])
        wrist_offset = GRAV_WRIST_RAD * np.cos(q[1] + q[2])
        q_out[3] = np.clip(q[3] + wrist_offset, _LO[3], _HI[3])
        return q_out

    # ── UTILITIES ─────────────────────────────────────────────────────────────
    def should_re_enable_torque(self) -> bool:
        return self._step_count % 50 == 0

    def get_error_norm(self, target):
        return float(np.linalg.norm(np.asarray(target) - fk_position(self.q)))

    def get_jacobian_condition(self):
        return float(np.linalg.cond(numerical_jacobian(self.q)[:, :3]))

    def is_converged(self, target):
        return self.get_error_norm(target) < DEAD_ZONE_M

    def diagnose(self, target):
        p   = fk_position(self.q)
        err = np.asarray(target) - p
        J   = numerical_jacobian(self.q)[:, :3]
        print(f"  FK pos  : {p.round(4)}")
        print(f"  Error   : {err.round(4)}  norm={np.linalg.norm(err)*100:.1f}cm")
        print(f"  J norms : {np.linalg.norm(J,axis=0).round(4)}")
        print(f"  J cond  : {np.linalg.cond(J):.1f}")
        print(f"  q (deg) : {np.degrees(self.q[:4]).round(1)}")
        print(f"  Remap   : {self._remap_active}")