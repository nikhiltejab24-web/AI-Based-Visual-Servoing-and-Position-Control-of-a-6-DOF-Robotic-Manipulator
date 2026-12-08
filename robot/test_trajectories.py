"""
test_trajectories.py  —  Circle, Square, Figure-8 parallel to the ground.

Base rotates a FULL 360° (0 → 4096 counts) while shoulder and elbow
are held fixed. Tip traces a horizontal circle in the air.

Requires the updated config.py with:
  SERVO_LIMITS[1] = (0, 4096)
  ANGLE_RANGES[1] = (0, radians(360))
"""

import time
import numpy as np
import sys
sys.path.insert(0, '.')

from servo_driver       import ServoDriver
from clik_controller    import CLIKController
from forward_kinematics import fk_position
from config             import HOME_ANGLES

PORT             = 'COM3'
DT               = 0.05
MAX_STEPS_PER_WP = 150
CONVERGE_THRESH  = 0.012

# Arm held at this config the whole time — proven safe range
Q2_FIXED = 50.0   # shoulder degrees — height ~37cm
Q3_FIXED = 15.0   # elbow degrees


def _wp(q1_deg, q2_deg, q3_deg):
    q2 = np.radians(q2_deg)
    q3 = np.radians(q3_deg)
    q4 = np.clip(-(q2 + q3), -np.radians(120), 0.0)
    return fk_position([np.radians(q1_deg), q2, q3, q4, 0.0])


def circle_waypoints(n=48):
    """
    Base rotates full 360°: q1 goes 0° → 360°.
    q2 and q3 fixed. Tip traces a complete horizontal circle.
    """
    pts = []
    for i in range(n + 1):
        q1 = 360.0 * i / n          # 0° to 360°
        pts.append(_wp(q1, Q2_FIXED, Q3_FIXED))
    return pts


def square_waypoints(steps_per_side=12):
    """
    Base rotates to 4 positions 90° apart (0°, 90°, 180°, 270°, 360°).
    At each corner the shoulder also shifts slightly to vary reach,
    making the path a rectangle instead of a pure circle.
    Corners:
      0°  + q2=55 → close
      90° + q2=45 → far
      180°+ q2=55 → close
      270°+ q2=45 → far
      360°+ q2=55 → close (loop closed)
    """
    corners_q = [
        (0,   55, Q3_FIXED),
        (90,  45, Q3_FIXED),
        (180, 55, Q3_FIXED),
        (270, 45, Q3_FIXED),
        (360, 55, Q3_FIXED),
    ]
    corners_p = [_wp(*c) for c in corners_q]

    pts = []
    for i in range(len(corners_p) - 1):
        for k in range(steps_per_side):
            t = k / steps_per_side
            pts.append((1 - t) * corners_p[i] + t * corners_p[i + 1])
    pts.append(corners_p[-1])
    return pts


def figure8_waypoints(n=72):
    """
    Base does two full 360° rotations.
    On the first rotation q2 is raised (arm closer in → smaller circle).
    On the second rotation q2 is lowered (arm extended → bigger circle).
    From above it looks like a figure-8 / two-loop spiral.
    """
    pts = []
    half = n // 2

    # First loop: q2=55 (arm in, smaller radius)
    for i in range(half + 1):
        q1 = 360.0 * i / half
        pts.append(_wp(q1, 55, Q3_FIXED))

    # Second loop: q2=45 (arm out, bigger radius)
    for i in range(1, half + 1):
        q1 = 360.0 * i / half
        pts.append(_wp(q1, 45, Q3_FIXED))

    return pts


# ── Runner ────────────────────────────────────────────────────────────────

def run_trajectory(clik, srv, waypoints, name):
    print(f"\n{'─'*58}")
    print(f"  {name}  ({len(waypoints)} waypoints)")
    print(f"  z range: {min(p[2] for p in waypoints)*100:.1f}–"
          f"{max(p[2] for p in waypoints)*100:.1f} cm")
    print(f"{'─'*58}")

    missed  = 0
    t_start = time.time()

    for idx, target in enumerate(waypoints):
        for _ in range(MAX_STEPS_PER_WP):
            q_servo = clik.step(target)
            q_servo = clik.apply_shoulder_remap_if_needed(q_servo)
            srv.send_all(srv.angles_to_counts(q_servo))
            if clik.should_re_enable_torque():
                srv.re_enable_torque()
            if clik.get_error_norm(target) < CONVERGE_THRESH:
                break
            time.sleep(DT)

        err = clik.get_error_norm(target)
        if err >= CONVERGE_THRESH:
            missed += 1

        if idx % 8 == 0 or idx == len(waypoints) - 1:
            p = fk_position(clik.q)
            print(f"  WP {idx+1:3d}/{len(waypoints)} | "
                  f"err={err*1000:5.1f}mm | "
                  f"FK=[{p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}]")

    print(f"  Done. Missed {missed}/{len(waypoints)} WPs. "
          f"Time: {time.time()-t_start:.1f}s")


# ── Main ──────────────────────────────────────────────────────────────────

MENU = {
    '1': ("Circle   — full 360° base rotation, tip traces complete circle",
          circle_waypoints),
    '2': ("Square   — base stops at 0°/90°/180°/270°, tip traces rectangle",
          square_waypoints),
    '3': ("Figure-8 — two full rotations, inner loop then outer loop",
          figure8_waypoints),
    '4': ("All three in sequence",
          None),
}

print("\n" + "="*58)
print("  TRAJECTORY TEST  (parallel to ground, full 360°)")
print("="*58)
print(f"\n  Shoulder q2={Q2_FIXED}°, Elbow q3={Q3_FIXED}° (fixed)")
print(f"  Base q1: 0° → 360°  (counts 0 → 4096)")
print(f"  Height: ~37cm   Radius: ~12cm\n")
for k, (desc, _) in MENU.items():
    print(f"  [{k}] {desc}")

choice = input(f"\nPick (1-4): ").strip()
if choice not in MENU:
    choice = '1'

srv  = ServoDriver(port=PORT)
clik = CLIKController()
srv.connect()

print("\nMoving to home...")
srv.send_all(srv.angles_to_counts(HOME_ANGLES))
time.sleep(2.0)
clik.reset()

start = _wp(90, Q2_FIXED, Q3_FIXED)
print(f"Moving to start {start.round(4)} ...")
for _ in range(200):
    q_servo = clik.step(start)
    srv.send_all(srv.angles_to_counts(q_servo))
    time.sleep(DT)
    if clik.get_error_norm(start) < 0.008:
        break
time.sleep(0.5)
print(f"  Ready. FK = {fk_position(clik.q).round(4)}")

try:
    if choice == '4':
        for k in ['1', '2', '3']:
            desc, gen = MENU[k]
            run_trajectory(clik, srv, gen(), desc)
            for _ in range(80):
                srv.send_all(srv.angles_to_counts(clik.step(start)))
                time.sleep(DT)
                if clik.get_error_norm(start) < 0.008:
                    break
            time.sleep(0.4)
    else:
        desc, gen = MENU[choice]
        run_trajectory(clik, srv, gen(), desc)

except KeyboardInterrupt:
    print("\nAborted.")

input("\nPress Enter to return home and disconnect...")
clik.reset()
srv.re_enable_torque()
srv.send_all(srv.angles_to_counts(HOME_ANGLES))
time.sleep(2.0)
srv.disconnect()
print("Done.")