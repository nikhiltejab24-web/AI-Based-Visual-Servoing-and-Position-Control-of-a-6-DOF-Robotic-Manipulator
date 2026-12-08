"""
sweep.py  —  Search sweep for when the object is not visible.

When the camera loses the object, the arm sweeps through a fixed
sequence of safe poses. These are all within the low-torque shoulder
range (count 163-1000) so no struggling.

The sweep is a slow oscillation covering the likely workspace
in front of the robot. Each pose is held for HOLD_STEPS steps
before moving to the next.
"""

import numpy as np
from forward_kinematics import fk_position

# Sweep poses: [q1_deg, q2_deg, q3_deg]
# Chosen to cover front workspace without entering high-torque shoulder range
_SWEEP_POSES_DEG = [
    [ 90,  38,  20],   # home-ish, centre
    [ 70,  38,  20],   # centre-left
    [110,  38,  20],   # centre-right
    [ 90,  25,  20],   # lower/farther
    [ 70,  25,  20],   # lower-left
    [110,  25,  20],   # lower-right
    # NOTE: higher poses (q2=50°) removed — they put the arm in a
    # "shoulder horizontal, elbow up" configuration. When tracking
    # acquired from that pose the arm lurched upward before correcting.
    # The low/mid poses cover the workspace adequately.
]

HOLD_STEPS = 30   # steps to hold each sweep pose before advancing


class SearchSweep:
    """
    Returns a new target position every HOLD_STEPS CLIK steps.
    Cycles through _SWEEP_POSES_DEG indefinitely.
    """

    def __init__(self):
        self._poses = [
            np.array([np.radians(q1), np.radians(q2), np.radians(q3),
                      np.clip(-(np.radians(q2)+np.radians(q3)), -np.radians(120), 0),
                      0.0])
            for q1, q2, q3 in _SWEEP_POSES_DEG
        ]
        self._targets = [fk_position(p) for p in self._poses]
        self._idx     = 0
        self._step    = 0

    def next_target(self, q_current: np.ndarray) -> np.ndarray:
        """
        Returns the current sweep target.
        Advances to next pose every HOLD_STEPS calls.
        """
        self._step += 1
        if self._step >= HOLD_STEPS:
            self._step = 0
            self._idx  = (self._idx + 1) % len(self._targets)
        return self._targets[self._idx]

    def reset(self):
        self._idx  = 0
        self._step = 0