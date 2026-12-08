"""
run_fk_with_gripper.py  —  Forward-kinematics arm runner + gripper control

Hardware setup
──────────────
Servo  ID  Type   Joint         Notes
   1   STS  Base          q1   0–180°,  counts 0–1000
   2   STS  Shoulder      q2   0–120°,  counts 163–2284
   3   SCS  Elbow         q3   0–45°,   counts 146–822  (INVERTED: 0°=822, 45°=146)
   4   SCS  WristPitch    q4   -120–0°, counts 820–120  (INVERTED: 0°=120, -120°=820)
   5   SCS  WristRot      q5   0–90°,   counts 200–800
   6   SCS  Gripper       q6   0–90°,   counts 200–820  ← same SCS motor as 3/4/5
                                         0°=fully open, 90°=fully closed
                                         Adjust GRIPPER_OPEN_COUNT / GRIPPER_CLOSE_COUNT
                                         to match your physical travel.

Gripper calibration
───────────────────
The gripper uses the same SCS15 motor as elbow/wrist.  Because SCS15 counts
run 0–1023 and the physical gripper travel is limited, we use two explicit
count values instead of an angle range:

  GRIPPER_OPEN_COUNT  = 200   ← fingers fully open  (measure yours)
  GRIPPER_CLOSE_COUNT = 700   ← fingers fully closed (measure yours)

  To find YOUR values: run the script, choose option 6 (gripper test), and
  use the +/- keys to jog the gripper until it just opens/closes.  Write
  those counts into the constants above.

Usage
─────
  python run_fk_with_gripper.py           # uses COM3 at 1 000 000 baud
  python run_fk_with_gripper.py --port COM5
  python run_fk_with_gripper.py --port /dev/ttyUSB0

Menu options
────────────
  [1-9]  Move arm to one of the pre-defined FK poses
  [g]    Gripper submenu  (open / close / set angle)
  [j]    Joint jog mode   (manually enter q1..q5 in degrees, arm moves)
  [h]    Return to HOME and re-enable torque
  [d]    Diagnose — print FK position + all servo counts
  [q]    Quit (returns home first)
"""

import sys
import time
import argparse
import numpy as np
import serial

# ── Serial / servo constants ───────────────────────────────────────────────
SERIAL_BAUD = 1_000_000

# ── Servo type table (IDs 1-6) ─────────────────────────────────────────────
SERVO_TYPE = {
    1: 'STS',   # Base
    2: 'STS',   # Shoulder
    3: 'SCS',   # Elbow
    4: 'SCS',   # WristPitch
    5: 'SCS',   # WristRot
    6: 'SCS',   # Gripper  ← NEW
}

# ── Count limits (lo, hi) per servo ───────────────────────────────────────
# For inverted servos lo > hi physically but we store them
# in the "lo_angle → lo_count, hi_angle → hi_count" sense.
# angle_to_count() handles the direction automatically.
SERVO_LIMITS = {
    1: (0,    1000),
    2: (163,  2284),
    3: (146,   822),   # Elbow:      inverted (0° = count 822)
    4: (820,   120),   # WristPitch: inverted (0° = count 820)
    5: (200,   800),
    6: (200,   820),   # Gripper:    NOT inverted  — open=200, closed≈700-820
}

# ── Angle ranges (lo_angle_rad, hi_angle_rad) per servo ───────────────────
ANGLE_RANGES = {
    1: (0.0,               np.radians(180)),
    2: (0.0,               np.radians(120)),
    3: (0.0,               np.radians(45)),
    4: (-np.radians(120),  0.0),
    5: (0.0,               np.radians(90)),
    6: (0.0,               np.radians(90)),   # 0°=open, 90°=closed
}

# ── Gripper travel counts (tune these to YOUR motor) ──────────────────────
#   Move the arm, jog the gripper with the gripper test menu and note counts.
GRIPPER_OPEN_COUNT  = 200   # fully open  — fingers apart
GRIPPER_CLOSE_COUNT = 700   # fully closed — fingers gripping

# ── Home joint angles (radians) — matches original config.py HOME_ANGLES ──
HOME_ANGLES = np.array([
    np.radians(84.2),   # q1 Base       count≈468
    np.radians(38.4),   # q2 Shoulder   count≈841
    np.radians(38.7),   # q3 Elbow      count≈240
    np.radians(-77.1),  # q4 WristPitch = -(q2+q3)
    np.radians(0.0),    # q5 WristRot   count≈200
])
HOME_GRIPPER = GRIPPER_OPEN_COUNT  # gripper open at home

# ── DH link lengths (metres) — unchanged from forward_kinematics.py ────────
D1 = 0.069
L2 = 0.060
L3 = 0.0775
D4 = 0.07874
L4 = 0.03302
D5 = 0.110

# ── Pre-defined FK poses ────────────────────────────────────────────────────
# Format: (name, [q1_deg, q2_deg, q3_deg, q4_deg, q5_deg], gripper_pct)
#   q4 = wrist pitch: leave as None to auto-compute -(q2+q3) (level wrist)
#   gripper_pct: 0.0 = fully open, 1.0 = fully closed
FK_POSES = [
    # name              q1     q2     q3     q4      q5    grip%
    ("home",           [ 84.2, 38.4,  38.7,  None,   0.0], 0.0),
    ("reach_out_low",  [ 90.0, 10.0,  10.0,  None,   0.0], 0.0),
    ("reach_out_mid",  [ 90.0, 35.0,  20.0,  None,   0.0], 0.0),
    ("left_wide",      [ 60.0, 45.0,  25.0,  None,   0.0], 0.0),
    ("right_wide",     [120.0, 45.0,  25.0,  None,   0.0], 0.0),
    ("left_low_out",   [ 70.0, 15.0,  15.0,  None,   0.0], 0.0),
    ("right_low_out",  [110.0, 15.0,  15.0,  None,   0.0], 0.0),
    ("up_center",      [ 90.0, 70.0,  10.0,  None,   0.0], 0.0),
    ("pick_pose",      [ 90.0, 20.0,  35.0,  None,  45.0], 0.0),   # wrist rotated, open gripper
    ("place_pose",     [ 90.0, 20.0,  35.0,  None,  45.0], 1.0),   # same, closed gripper
]


# ══════════════════════════════════════════════════════════════════════════════
#  FORWARD KINEMATICS  (copied + extended from forward_kinematics.py)
# ══════════════════════════════════════════════════════════════════════════════

def _T01(t1):
    c, s = np.cos(t1), np.sin(t1)
    return np.array([[ s,  0, -c,  0],
                     [-c,  0, -s,  0],
                     [ 0,  1,  0, D1],
                     [ 0,  0,  0,  1]], dtype=float)

def _T12(t2):
    c, s = np.cos(t2), np.sin(t2)
    return np.array([[c, -s, 0, L2*c],
                     [s,  c, 0, L2*s],
                     [0,  0, 1,    0],
                     [0,  0, 0,    1]], dtype=float)

def _T23(t3):
    c, s = np.cos(t3), np.sin(t3)
    return np.array([[c, -s, 0, L3*c],
                     [s,  c, 0, L3*s],
                     [0,  0, 1,    0],
                     [0,  0, 0,    1]], dtype=float)

_T3_3p = np.array([[0, -1, 0,  0],
                   [1,  0, 0,  0],
                   [0,  0, 1,  0],
                   [0,  0, 0,  1]], dtype=float)

_T3p_3pp = np.array([[1, 0, 0, L4],
                     [0, 1, 0,  0],
                     [0, 0, 1,  0],
                     [0, 0, 0,  1]], dtype=float)

_T3pp_3ppp = np.array([[1,  0,  0, 0],
                       [0,  0, -1, 0],
                       [0,  1,  0, 0],
                       [0,  0,  0, 1]], dtype=float)

def _T3ppp_4(t4):
    c, s = np.cos(t4), np.sin(t4)
    return np.array([[c, -s, 0,  0],
                     [s,  c, 0,  0],
                     [0,  0, 1, D4],
                     [0,  0, 0,  1]], dtype=float)

def _T45(t5):
    c, s = np.cos(t5), np.sin(t5)
    return np.array([[c, -s, 0,  0],
                     [s,  c, 0,  0],
                     [0,  0, 1, D5],
                     [0,  0, 0,  1]], dtype=float)

def fk_T05(q):
    """Full 4×4 tip transform for joint angles q (5-vector, radians)."""
    t1, t2, t3, t4, t5 = (float(x) for x in q)
    return (_T01(t1) @ _T12(t2) @ _T23(t3)
            @ _T3_3p @ _T3p_3pp @ _T3pp_3ppp
            @ _T3ppp_4(t4) @ _T45(t5))

def fk_position(q):
    """End-effector XYZ position in robot base frame (metres)."""
    return fk_T05(q)[:3, 3].copy()


# ══════════════════════════════════════════════════════════════════════════════
#  SERVO DRIVER  (self-contained, mirrors servo_driver.py + gripper ID 6)
# ══════════════════════════════════════════════════════════════════════════════

GOAL_POS_REG     = 0x2A
TORQUE_EN_REG    = 0x28
TORQUE_LIM_REG   = 0x22
WRITE_INSTR      = 0x03
SYNC_WRITE_INSTR = 0x83
MAX_COUNT_STS    = 4095
MAX_COUNT_SCS    = 1023
ALL_IDS          = [1, 2, 3, 4, 5, 6]   # includes gripper


class ArmDriver:
    """Serial driver for IDs 1-6 including gripper (ID 6, SCS)."""

    def __init__(self, port: str, baud: int = SERIAL_BAUD):
        self.port = port
        self.baud = baud
        self.ser  = None

    # ── Connection ────────────────────────────────────────────────────────
    def connect(self):
        self.ser = serial.Serial(
            self.port, self.baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.1)
        time.sleep(0.5)
        print(f"[Driver] Connected on {self.port} @ {self.baud} baud")
        self._init_all()

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[Driver] Disconnected")

    def _init_all(self):
        """Enable torque + set max torque limit on all 6 servos."""
        print("[Driver] Enabling torque on servos 1-6 ...")
        for sid in ALL_IDS:
            self._write_byte(sid, TORQUE_EN_REG, 1)
            time.sleep(0.005)
            self._write_word(sid, TORQUE_LIM_REG, 1000)
            time.sleep(0.005)
        print("[Driver] Init complete.")

    def re_enable_torque(self):
        for sid in ALL_IDS:
            self._write_byte(sid, TORQUE_EN_REG, 1)
            time.sleep(0.003)

    # ── Low-level packet helpers ──────────────────────────────────────────
    def _checksum(self, data: list) -> int:
        return (~sum(data)) & 0xFF

    def _write_byte(self, sid: int, reg: int, val: int):
        if not self._ok():
            return
        params = [sid, 4, WRITE_INSTR, reg, val & 0xFF]
        pkt    = bytes([0xFF, 0xFF] + params + [self._checksum(params)])
        self.ser.write(pkt)
        time.sleep(0.002)

    def _write_word(self, sid: int, reg: int, val: int):
        if not self._ok():
            return
        stype = SERVO_TYPE[sid]
        lo, hi = val & 0xFF, (val >> 8) & 0xFF
        data_bytes = [lo, hi] if stype == 'STS' else [hi, lo]
        params = [sid, 5, WRITE_INSTR, reg] + data_bytes
        pkt    = bytes([0xFF, 0xFF] + params + [self._checksum(params)])
        self.ser.write(pkt)
        time.sleep(0.002)

    def _ok(self) -> bool:
        return self.ser is not None and self.ser.is_open

    # ── Sync write — all servos in ONE packet ─────────────────────────────
    def _build_sync_packet(self, positions: dict) -> bytes:
        """
        positions: {servo_id: count, ...}
        Builds a single Feetech SYNC WRITE packet for all IDs present.
        STS = little-endian, SCS = big-endian.
        """
        entries = []
        for sid in ALL_IDS:
            if sid not in positions:
                continue
            stype   = SERVO_TYPE[sid]
            max_pos = MAX_COUNT_STS if stype == 'STS' else MAX_COUNT_SCS
            lo_lim, hi_lim = SERVO_LIMITS[sid]
            pos = int(np.clip(positions[sid],
                              min(lo_lim, hi_lim),
                              max(lo_lim, hi_lim)))
            pos = int(np.clip(pos, 0, max_pos))
            lo, hi = pos & 0xFF, (pos >> 8) & 0xFF
            if stype == 'STS':
                entries += [sid, lo, hi]
            else:
                entries += [sid, hi, lo]

        data_len = 2
        body   = [SYNC_WRITE_INSTR, GOAL_POS_REG, data_len] + entries
        length = len(body) + 1
        header = [0xFE, length]
        full   = header + body
        return bytes([0xFF, 0xFF] + full + [self._checksum(full)])

    def send_all(self, positions: dict):
        """Send position counts for all specified servo IDs in one packet."""
        if not self._ok():
            return
        self.ser.write(self._build_sync_packet(positions))

    def send_gripper(self, count: int):
        """Send position to gripper only (ID 6), immediately."""
        lo_lim, hi_lim = SERVO_LIMITS[6]
        count = int(np.clip(count, min(lo_lim, hi_lim), max(lo_lim, hi_lim)))
        self.send_all({6: count})

    # ── Angle ↔ count conversion ──────────────────────────────────────────
    def angle_to_count(self, sid: int, angle_rad: float) -> int:
        """
        Convert joint angle (radians) to servo count.

        Inversion logic:
          IDs 3, 4, 6(gripper if inverted): use hi→lo count direction.
          All others: use lo→hi count direction.

        Gripper (ID 6) is NOT inverted here — open(0°)=low count, closed(90°)=high count.
        Elbow (ID 3) IS inverted: 0°=822, 45°=146.
        WristPitch (ID 4) IS inverted: 0°=820, -120°=120... wait, lo_angle=-120° maps
        to lo_count=820 and hi_angle=0° maps to hi_count=120.  So it is inverted too.
        """
        lo_count, hi_count = SERVO_LIMITS[sid]
        lo_angle, hi_angle = ANGLE_RANGES[sid]
        span_angle = hi_angle - lo_angle
        if abs(span_angle) < 1e-9:
            return lo_count
        t = np.clip((angle_rad - lo_angle) / span_angle, 0.0, 1.0)
        # Elbow (ID 3): stored as (lo_count=146, hi_count=822) but is INVERTED.
        #   Original servo_driver: count = hi_count + t*(lo_count - hi_count)
        #   t=0 (0°) → 822,  t=1 (45°) → 146   ← arm straightens = count rises
        # WristPitch (ID 4): stored as (lo_count=820, hi_count=120), already inverted
        #   so the standard formula lo + t*(hi-lo) naturally goes 820→120 correctly.
        # Gripper (ID 6): normal direction, open(0°)=200, closed(90°)=820.
        if sid == 3:
            count = hi_count + t * (lo_count - hi_count)   # explicit inversion
        else:
            count = lo_count + t * (hi_count - lo_count)   # handles 4,5,6 correctly
        return int(np.clip(count,
                           min(lo_count, hi_count),
                           max(lo_count, hi_count)))

    def angles_to_counts(self, q5: np.ndarray) -> dict:
        """Convert 5-element joint angle array to count dict {1..5}."""
        return {i + 1: self.angle_to_count(i + 1, float(q5[i]))
                for i in range(5)}

    def gripper_pct_to_count(self, pct: float) -> int:
        """
        pct: 0.0 = fully open (GRIPPER_OPEN_COUNT)
             1.0 = fully closed (GRIPPER_CLOSE_COUNT)
        """
        pct   = float(np.clip(pct, 0.0, 1.0))
        count = int(GRIPPER_OPEN_COUNT + pct * (GRIPPER_CLOSE_COUNT - GRIPPER_OPEN_COUNT))
        lo, hi = SERVO_LIMITS[6]
        return int(np.clip(count, min(lo, hi), max(lo, hi)))


# ══════════════════════════════════════════════════════════════════════════════
#  FK POSE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _build_q(q1_deg, q2_deg, q3_deg, q4_deg_or_none, q5_deg) -> np.ndarray:
    """
    Build a 5-element joint angle array (radians).
    If q4 is None, the wrist pitch is auto-computed as -(q2+q3)
    so the wrist stays level (horizontal gripper).
    """
    q2 = np.radians(q2_deg)
    q3 = np.radians(q3_deg)
    if q4_deg_or_none is None:
        q4 = np.clip(-(q2 + q3), np.radians(-120), 0.0)
    else:
        q4 = np.clip(np.radians(q4_deg_or_none), np.radians(-120), 0.0)
    return np.array([np.radians(q1_deg), q2, q3, q4, np.radians(q5_deg)])


def _move_to_pose(drv: ArmDriver, q: np.ndarray, grip_count: int,
                  move_time_s: float = 1.5):
    """
    Send FK pose + gripper in one sync packet, then wait move_time_s.
    Arm and gripper move simultaneously.
    """
    counts = drv.angles_to_counts(q)
    counts[6] = grip_count
    drv.send_all(counts)
    time.sleep(move_time_s)


# ══════════════════════════════════════════════════════════════════════════════
#  DIAGNOSTIC PRINT
# ══════════════════════════════════════════════════════════════════════════════

def _diagnose(drv: ArmDriver, q: np.ndarray, grip_count: int):
    p       = fk_position(q)
    counts  = drv.angles_to_counts(q)
    counts[6] = grip_count
    grip_pct = (grip_count - GRIPPER_OPEN_COUNT) / max(
        1, GRIPPER_CLOSE_COUNT - GRIPPER_OPEN_COUNT) * 100
    print()
    print("  ── FK Diagnostic ──────────────────────────────────────")
    print(f"  EE position  : x={p[0]:+.4f}  y={p[1]:+.4f}  z={p[2]:+.4f}  m")
    print(f"  Joints (deg) : q1={np.degrees(q[0]):6.1f}  q2={np.degrees(q[1]):6.1f}"
          f"  q3={np.degrees(q[2]):6.1f}  q4={np.degrees(q[3]):6.1f}  q5={np.degrees(q[4]):6.1f}")
    print(f"  Servo counts : base={counts[1]:4d}  shldr={counts[2]:4d}"
          f"  elbow={counts[3]:4d}  wrist={counts[4]:4d}  wrot={counts[5]:4d}")
    print(f"  Gripper      : count={counts[6]:4d}  ({grip_pct:.0f}% closed)")
    print("  ───────────────────────────────────────────────────────")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  GRIPPER SUBMENU
# ══════════════════════════════════════════════════════════════════════════════

def _gripper_menu(drv: ArmDriver) -> int:
    """Interactive gripper control. Returns final count."""
    current = GRIPPER_OPEN_COUNT
    drv.send_gripper(current)

    print()
    print("  ── Gripper menu ────────────────────────────────────────")
    print("  [o] Open fully        [c] Close fully")
    print("  [+] Close 5%          [-] Open 5%")
    print("  [s] Set exact count   [b] Back to main menu")
    print("  ────────────────────────────────────────────────────────")

    travel = GRIPPER_CLOSE_COUNT - GRIPPER_OPEN_COUNT

    while True:
        lo, hi = SERVO_LIMITS[6]
        pct = (current - GRIPPER_OPEN_COUNT) / max(1, travel) * 100
        pct = np.clip(pct, 0, 100)
        choice = input(f"  Gripper count={current} ({pct:.0f}% closed) > ").strip().lower()

        if choice == 'o':
            current = GRIPPER_OPEN_COUNT
        elif choice == 'c':
            current = GRIPPER_CLOSE_COUNT
        elif choice == '+':
            current = int(np.clip(current + travel * 0.05,
                                  min(lo, hi), max(lo, hi)))
        elif choice == '-':
            current = int(np.clip(current - travel * 0.05,
                                  min(lo, hi), max(lo, hi)))
        elif choice == 's':
            raw = input("  Enter count: ").strip()
            try:
                current = int(np.clip(int(raw), min(lo, hi), max(lo, hi)))
            except ValueError:
                print("  Invalid number.")
                continue
        elif choice == 'b':
            break
        else:
            print("  Unknown command.")
            continue

        drv.send_gripper(current)
        time.sleep(0.3)

    return current


# ══════════════════════════════════════════════════════════════════════════════
#  JOINT JOG MODE
# ══════════════════════════════════════════════════════════════════════════════

def _jog_menu(drv: ArmDriver, q: np.ndarray, grip_count: int):
    """
    Let the user type joint angles directly (degrees).
    q4 = None keeps the level-wrist coupling.
    Returns (new_q, new_grip_count).
    """
    print()
    print("  ── Joint jog ───────────────────────────────────────────")
    print("  Enter angles in degrees.  Press Enter to keep current.")
    print("  q4: leave blank to auto-level the wrist.")
    print("  Type 'b' for any joint to cancel and go back.")
    print("  ────────────────────────────────────────────────────────")

    LIMITS_DEG = {
        1: (0,   180),
        2: (0,   120),
        3: (0,    45),
        4: (-120,  0),
        5: (0,    90),
    }

    new_q = q.copy()
    for idx, name in enumerate(['q1(Base)', 'q2(Shoulder)', 'q3(Elbow)',
                                 'q4(WristPitch)', 'q5(WristRot)']):
        cur_deg = np.degrees(new_q[idx])
        lo, hi  = LIMITS_DEG[idx + 1]
        raw = input(f"  {name} [{lo}..{hi}°, current={cur_deg:.1f}]: ").strip()
        if raw.lower() == 'b':
            return q, grip_count
        if raw == '':
            continue
        try:
            val = float(raw)
            new_q[idx] = np.clip(np.radians(val), np.radians(lo), np.radians(hi))
        except ValueError:
            print("  Invalid — keeping current.")

    # If q4 is at the auto-level value, recalculate
    auto_q4 = np.clip(-(new_q[1] + new_q[2]), np.radians(-120), 0.0)
    if abs(new_q[3] - auto_q4) < np.radians(1):
        new_q[3] = auto_q4   # recompute coupling

    # Gripper
    lo, hi = SERVO_LIMITS[6]
    raw = input(f"  Gripper count [{min(lo,hi)}..{max(lo,hi)}, current={grip_count}]: ").strip()
    if raw.lower() != 'b' and raw != '':
        try:
            grip_count = int(np.clip(int(raw), min(lo, hi), max(lo, hi)))
        except ValueError:
            print("  Invalid — keeping current.")

    _move_to_pose(drv, new_q, grip_count)
    _diagnose(drv, new_q, grip_count)
    return new_q, grip_count


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN MENU
# ══════════════════════════════════════════════════════════════════════════════

def _print_main_menu():
    print()
    print("═" * 58)
    print("  FK ARM RUNNER  —  6-servo arm + gripper")
    print("═" * 58)
    print("  Poses:")
    for i, (name, angles_deg, grip_pct) in enumerate(FK_POSES):
        q_disp = _build_q(*angles_deg[0:3],
                           angles_deg[3] if len(angles_deg) > 3 else None,
                           angles_deg[4] if len(angles_deg) > 4 else 0.0)
        p = fk_position(q_disp)
        print(f"  [{i+1:2d}] {name:<18s}  "
              f"FK=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})m  "
              f"grip={grip_pct*100:.0f}%")
    print()
    print("  [g]  Gripper menu (open/close/jog)")
    print("  [j]  Joint jog (type angles manually)")
    print("  [h]  Go HOME + re-enable torque")
    print("  [d]  Diagnose current state")
    print("  [q]  Quit")
    print("═" * 58)


def run(port: str):
    drv = ArmDriver(port)
    drv.connect()

    # Move to home, gripper open
    q_cur         = HOME_ANGLES.copy()
    grip_cur      = HOME_GRIPPER
    home_counts   = drv.angles_to_counts(q_cur)
    home_counts[6] = grip_cur
    print("\nMoving to HOME ...")
    drv.send_all(home_counts)
    time.sleep(2.0)
    _diagnose(drv, q_cur, grip_cur)

    try:
        while True:
            _print_main_menu()
            raw = input("  Choice: ").strip().lower()

            # ── numbered pose ──────────────────────────────────────────────
            if raw.isdigit():
                idx = int(raw) - 1
                if 0 <= idx < len(FK_POSES):
                    name, angles_deg, grip_pct = FK_POSES[idx]
                    q4_raw = angles_deg[3] if len(angles_deg) > 3 else None
                    q5_raw = angles_deg[4] if len(angles_deg) > 4 else 0.0
                    q_new  = _build_q(angles_deg[0], angles_deg[1],
                                      angles_deg[2], q4_raw, q5_raw)
                    grip_new = drv.gripper_pct_to_count(grip_pct)
                    print(f"\n  → Moving to '{name}' ...")
                    _move_to_pose(drv, q_new, grip_new)
                    q_cur   = q_new.copy()
                    grip_cur = grip_new
                    _diagnose(drv, q_cur, grip_cur)
                else:
                    print(f"  No pose #{raw}. Choose 1–{len(FK_POSES)}.")

            # ── gripper menu ───────────────────────────────────────────────
            elif raw == 'g':
                grip_cur = _gripper_menu(drv)

            # ── joint jog ─────────────────────────────────────────────────
            elif raw == 'j':
                q_cur, grip_cur = _jog_menu(drv, q_cur, grip_cur)

            # ── home ──────────────────────────────────────────────────────
            elif raw == 'h':
                print("\n  → Returning HOME ...")
                drv.re_enable_torque()
                q_cur   = HOME_ANGLES.copy()
                grip_cur = HOME_GRIPPER
                home_counts     = drv.angles_to_counts(q_cur)
                home_counts[6]  = grip_cur
                drv.send_all(home_counts)
                time.sleep(2.0)
                _diagnose(drv, q_cur, grip_cur)

            # ── diagnose ──────────────────────────────────────────────────
            elif raw == 'd':
                _diagnose(drv, q_cur, grip_cur)

            # ── quit ──────────────────────────────────────────────────────
            elif raw == 'q':
                print("\n  → Returning HOME before quit ...")
                q_cur   = HOME_ANGLES.copy()
                grip_cur = HOME_GRIPPER
                home_counts     = drv.angles_to_counts(q_cur)
                home_counts[6]  = grip_cur
                drv.send_all(home_counts)
                time.sleep(2.0)
                break

            else:
                print("  Unknown command.")

    except KeyboardInterrupt:
        print("\n  Interrupted — returning home ...")
        q_cur  = HOME_ANGLES.copy()
        home_counts     = drv.angles_to_counts(q_cur)
        home_counts[6]  = GRIPPER_OPEN_COUNT
        drv.send_all(home_counts)
        time.sleep(1.5)

    finally:
        drv.disconnect()
        print("Done.")


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="FK arm runner with gripper — Feetech STS+SCS arm")
    parser.add_argument("--port", default="COM3",
                        help="Serial port, e.g. COM3 or /dev/ttyUSB0")
    args = parser.parse_args()
    run(args.port)