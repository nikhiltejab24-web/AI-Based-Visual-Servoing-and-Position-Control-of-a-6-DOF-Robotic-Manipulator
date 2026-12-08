import numpy as np

SERIAL_PORT = 'COM3'
SERIAL_BAUD = 1000000

SERVO_TYPE = {
    1: 'STS',   # Base
    2: 'STS',   # Shoulder
    3: 'SCS',   # Elbow
    4: 'SCS',   # WristPitch
    5: 'SCS',   # WristRot
    6: 'SCS',   # Gripper
}

SERVO_LIMITS = {
    1: (0,    1000),
    2: (163,  2284),
    3: (146,   822),   # Elbow:      inverted — zero angle = max count
    4: (820,   120),   # WristPitch: inverted — zero angle = max count (820)
    5: (200,   800),
    6: (200,   800),   # Gripper:    200=open, 800=closed
}

ANGLE_RANGES = {
    1: (0.0,               np.radians(180)),
    2: (0.0,               np.radians(120)),
    3: (0.0,               np.radians(45)),
    4: (-np.radians(120),  0.0),
    5: (0.0,               np.radians(90)),
}

# ── Home position ──────────────────────────────────────────────────────────
# Counts {468, 841, 240, 800, 194} — shoulder mid, elbow ~mid, wrist neutral
# FK ≈ [0.074, -0.008, 0.373]  Jacobian cond ≈ 14.7
HOME_ANGLES = np.array([
    np.radians(84.2),   # q1 Base       count≈468
    np.radians(38.4),   # q2 Shoulder   count≈841
    np.radians(38.7),   # q3 Elbow      count≈240
    np.radians(-77.1),  # q4 WristPitch = -(q2+q3)
    np.radians(0.0),    # q5 WristRot   count≈200
])

# ── Gravity compensation ───────────────────────────────────────────────────
K_GRAV_SHOULDER = 250
K_GRAV_WRIST    = 60

# ── Null-space joint-centering weights ────────────────────────────────────
# The CLIK now uses a null-space projection to pull joints toward their
# preferred (low-torque) midpoints. This prevents CLIK from converging to
# joint-limit solutions and keeps the shoulder in the low-torque range.
#
# Preferred angle for each joint (index 0=q1 .. 4=q5):
# Shoulder preferred at 40° (count≈858) — stays in low-torque range
# Elbow preferred at 22° (count≈490) — midpoint of useful range
NULL_SPACE_PREFERRED = np.array([
    np.radians(90.0),   # q1: base prefers centre
    np.radians(40.0),   # q2: shoulder — STRONGLY prefer low side (163-841)
    np.radians(22.0),   # q3: elbow midpoint
    np.radians(-62.0),  # q4: wrist midpoint of [-120, 0]
    np.radians(0.0),    # q5: wrist-rot neutral
])
# Gain for null-space attraction (higher = stronger pull toward preferred)
# Shoulder gets extra weight because of the physical torque problem
NULL_SPACE_GAIN = np.array([0.3, 0.8, 0.5, 0.0, 0.0])

# ── REACHABLE TARGETS ──────────────────────────────────────────────────────
# REDESIGNED for PHYSICALLY OBVIOUS differences.
#
# Each target is derived directly from chosen joint angles so the FK is exact.
# Key design rule: adjacent targets differ by ≥15° on at least one major joint
# so the arm makes a clearly visible movement between them.
#
# Physical layout (from the front of the robot):
#
#   [9]reach_out_low  : arm almost HORIZONTAL, max reach, low Z   ← most different from all others
#   [1]reach_out_mid  : arm reaches far out at medium height
#   [2]left_wide      : medium height, strongly to the LEFT
#   [3]right_wide     : medium height, strongly to the RIGHT
#   [4]left_low_out   : low AND left (diagonal)
#   [5]right_low_out  : low AND right (diagonal)
#   [6]up_center      : arm pointing NEARLY VERTICAL, close to base
#   [7]left_high      : high AND left
#   [8]right_high     : high AND right
#
# Servo count summary (what you will SEE on the physical arm):
#   reach_out_low : base=500, shldr=339, elbow=671, wrist=700   ← shldr at LOW, elbow bent
#   reach_out_mid : base=500, shldr=781, elbow=521, wrist=525   ← shldr mid-low
#   left_wide     : base=333, shldr=958, elbow=446, wrist=450   ← base far LEFT
#   right_wide    : base=666, shldr=958, elbow=446, wrist=450   ← base far RIGHT
#   left_low_out  : base=388, shldr=428, elbow=596, wrist=650   ← low-left diagonal
#   right_low_out : base=611, shldr=428, elbow=596, wrist=650   ← low-right diagonal
#   up_center     : base=500, shldr=1400,elbow=671, wrist=400   ← shldr HIGH (struggles — see note)
#   left_high     : base=361, shldr=1311,elbow=671, wrist=425
#   right_high    : base=638, shldr=1311,elbow=671, wrist=425
#
# NOTE on up_center/left_high/right_high: these need shoulder count 1300-1400.
# If the shoulder physically struggles there, the CLIK will use a base rotation
# to remap them to the low-torque side automatically (see clik_controller.py).

REACHABLE_TARGETS = {
    # ── LOW / FAR REACH group — shoulder stays in 163-841 range ──
    'reach_out_low':   np.array([+0.298, -0.000, +0.202]),  # q=[90, 10, 10]  shldr=339
    'reach_out_mid':   np.array([+0.175, -0.000, +0.340]),  # q=[90, 35, 20]  shldr=781
    'left_wide':       np.array([+0.089, -0.051, +0.373]),  # q=[60, 45, 25]  shldr=958
    'right_wide':      np.array([+0.089, +0.051, +0.373]),  # q=[120,45, 25]  shldr=958
    'left_low_out':    np.array([+0.256, -0.093, +0.246]),  # q=[70, 15, 15]  shldr=428
    'right_low_out':   np.array([+0.256, +0.093, +0.246]),  # q=[110,15, 15]  shldr=428
    # ── HIGH group — redesigned to keep shoulder count ~887 (safe range) ──
    # Old targets needed shldr=1311-1400, arm gravity pulled shoulder down.
    # New: q2=41 q3=44 → shldr=887, z=37.6cm. Never enters 1223-2284 range.
    'up_center':       np.array([+0.036, -0.000, +0.377]),  # q=[90,  41, 44]  shldr=887
    'left_high':       np.array([+0.032, -0.015, +0.377]),  # q=[65,  41, 44]  shldr=887
    'right_high':      np.array([+0.032, +0.015, +0.377]),  # q=[115, 41, 44]  shldr=887
}

# ── Physical shoulder torque threshold ────────────────────────────────────
# If CLIK computes a shoulder angle that needs count > this value AND
# the arm has been stuck (heard struggling), CLIK will try a base remap.
# Set to 2284 to disable remapping entirely.
# Set to 1100 to remap any target that pushes shoulder above neutral.
SHOULDER_REMAP_THRESHOLD_COUNT = 1150   # counts — above this → try base rotation