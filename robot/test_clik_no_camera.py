"""
test_clik_no_camera.py  —  Multi-target sequential CLIK tour

BEHAVIOUR:
  Home → Target 1 → Target 2 → Target 3 → ... → Home
  The arm moves DIRECTLY from one target to the next without
  returning home between positions. CLIK starts from wherever
  the arm currently is and drives to the next waypoint.

SINGULARITY ESCAPE (shoulder at count 163, wrist at 120):
  When q2 ≈ 0° AND q3 ≈ 45°, the Jacobian column for q2 becomes
  nearly zero in Z — the shoulder has no leverage to lift the arm.
  Fix: if shoulder is below SINGULARITY_SHOULDER_DEG degrees, inject
  a direct shoulder lift before running CLIK. This bypasses the
  Jacobian and physically pulls the shoulder out of the dead-zone
  before normal CLIK resumes.
"""

import time
import numpy as np
import sys
sys.path.insert(0, '.')

from servo_driver      import ServoDriver
from clik_controller   import CLIKController
from forward_kinematics import fk_position
from config import (HOME_ANGLES, REACHABLE_TARGETS,
                    SERVO_LIMITS, ANGLE_RANGES)

# ── Settings ──────────────────────────────────────────────────────────────
PORT        = 'COM3'
MAX_STEPS   = 300       # max CLIK steps per waypoint
PRINT_EVERY = 10        # console print interval
DT          = 0.05      # seconds per step (20 Hz)

# Pause at each waypoint before moving to the next (seconds).
# Set to 0 for fully continuous motion.
HOLD_AT_WAYPOINT_S = 2

# Singularity escape: if shoulder angle is below this, inject a lift
SINGULARITY_SHOULDER_DEG = 8.0    # degrees — below this = near-zero Jacobian
ESCAPE_LIFT_STEPS        = 20     # steps to spend lifting shoulder out
ESCAPE_LIFT_RAD          = np.radians(2.0)   # shoulder lift per escape step

# ── Target descriptions ────────────────────────────────────────────────────
TARGET_DESCRIPTION = {
    'reach_out_low':  "Nearly HORIZONTAL, max reach, low Z ≈20cm",
    'reach_out_mid':  "Far out, medium height ≈34cm",
    'left_wide':      "Medium height, far LEFT",
    'right_wide':     "Medium height, far RIGHT",
    'left_low_out':   "Low + LEFT diagonal",
    'right_low_out':  "Low + RIGHT diagonal",
    'up_center':      "Nearly VERTICAL, arm straight up, base=90° (centre)",
    'left_high':      "High + FAR LEFT  (base=30°, 60° from centre)",
    'right_high':     "High + FAR RIGHT (base=150°, 60° from centre)",
}

_LO = np.array([ANGLE_RANGES[i+1][0] for i in range(5)])
_HI = np.array([ANGLE_RANGES[i+1][1] for i in range(5)])


# ── Singularity escape ────────────────────────────────────────────────────
def _escape_singularity_if_needed(clik, srv):
    """
    If shoulder (q2) is near 0° the Jacobian gives near-zero dPz/dq2,
    so CLIK cannot lift the arm even when commanded to.

    Fix: directly command shoulder to SINGULARITY_SHOULDER_DEG via
    servo counts (bypassing CLIK), then resume normal CLIK.
    This physically moves the shoulder out of the dead-zone.
    """
    q2_deg = np.degrees(clik.q[1])
    if q2_deg >= SINGULARITY_SHOULDER_DEG:
        return   # not in singularity, nothing to do

    print(f"\n  [SINGULARITY ESCAPE] q2={q2_deg:.1f}° < {SINGULARITY_SHOULDER_DEG}°")
    print(f"  Injecting direct shoulder lift for {ESCAPE_LIFT_STEPS} steps...")

    for _ in range(ESCAPE_LIFT_STEPS):
        # Directly increment shoulder in internal CLIK state
        q_new = clik.q.copy()
        q_new[1] = min(clik.q[1] + ESCAPE_LIFT_RAD, _HI[1])
        q_new[3] = np.clip(-(q_new[1] + q_new[2]), _LO[3], _HI[3])
        q_new    = np.clip(q_new, _LO, _HI)
        clik.q   = q_new.copy()
        clik._qprev = q_new.copy()

        q_servo = clik._apply_gravity_offset(clik.q)
        srv.send_all(srv.angles_to_counts(q_servo))
        srv.re_enable_torque()
        time.sleep(DT)

    print(f"  Escape done. q2 now {np.degrees(clik.q[1]):.1f}°. Resuming CLIK.")


# ── Single waypoint CLIK loop ─────────────────────────────────────────────
def move_to(target, target_name, clik, srv, waypoint_num, total):
    """
    Run CLIK from current arm position to `target`.
    Returns True if converged, False if timed out.
    """
    print(f"\n{'='*65}")
    print(f"  Waypoint {waypoint_num}/{total}: {target_name}")
    print(f"  Target:   [{target[0]:+.3f}, {target[1]:+.3f}, {target[2]:+.3f}] m")
    desc = TARGET_DESCRIPTION.get(target_name, "")
    if desc:
        print(f"  Desc:     {desc}")
    print(f"  Current FK: {fk_position(clik.q).round(4)}")
    print(f"  Distance:   {clik.get_error_norm(target)*100:.1f} cm")
    print(f"{'='*65}")
    print(f"{'Step':>4} | {'err cm':>6} | {'shldr cnt':>9} | "
          f"{'elbow cnt':>9} | {'wrist cnt':>9} | {'q2°':>5} | FK pos")
    print("-"*80)

    # Escape singularity before starting CLIK for this waypoint
    _escape_singularity_if_needed(clik, srv)

    stuck_count = 0
    prev_err    = 999.0
    converged   = False

    for step in range(MAX_STEPS):
        q_servo = clik.step(target)

        # Shoulder remap after arm has had time to move
        if step > 50:
            q_servo = clik.apply_shoulder_remap_if_needed(q_servo)

        counts = srv.angles_to_counts(q_servo)
        srv.send_all(counts)

        if clik.should_re_enable_torque():
            srv.re_enable_torque()

        err = clik.get_error_norm(target)

        if abs(err - prev_err) < 0.0003:
            stuck_count += 1
        else:
            stuck_count = 0
        prev_err = err

        if step % PRINT_EVERY == 0:
            p      = fk_position(clik.q)
            s_cnt  = counts[2]
            e_cnt  = counts[3]
            w_cnt  = counts[4]
            q2_deg = np.degrees(clik.q[1])
            remap  = " ← REMAP" if clik._remap_active else ""
            print(f"{step:4d} | {err*100:6.1f} | {s_cnt:9d} | {e_cnt:9d} | "
                  f"{w_cnt:9d} | {q2_deg:5.1f} | "
                  f"[{p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}]{remap}")

        # Shoulder stuck in high range → remap
        if stuck_count == 30:
            shldr_cnt = counts[2]
            print(f"\n{'='*65}")
            if shldr_cnt > 1150:
                print(f"  STUCK + shoulder HIGH (count={shldr_cnt}) → remap")
                q_servo = clik.apply_shoulder_remap_if_needed(q_servo)
                counts  = srv.angles_to_counts(q_servo)
                srv.send_all(counts)
            else:
                print(f"  STUCK — re-enabling torque (shldr={shldr_cnt})")
                srv.re_enable_torque()
                # Also try singularity escape if shoulder is low
                _escape_singularity_if_needed(clik, srv)
            print("  Diagnostic:")
            clik.diagnose(target)
            print(f"{'='*65}\n")
            stuck_count = 0

        if clik.is_converged(target):
            p = fk_position(clik.q)
            print(f"\n  ✓ CONVERGED  step={step}  err={err*100:.1f}cm")
            print(f"    FK:     [{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}]")
            print(f"    Target: [{target[0]:+.3f}, {target[1]:+.3f}, {target[2]:+.3f}]")
            fc = srv.angles_to_counts(clik.q)
            print(f"    Counts: base={fc[1]} shldr={fc[2]} "
                  f"elbow={fc[3]} wrist={fc[4]}")
            converged = True
            break

        time.sleep(DT)

    if not converged:
        print(f"\n  ⚠ Timeout after {MAX_STEPS} steps. "
              f"Final err={clik.get_error_norm(target)*100:.1f}cm. Moving on.")

    # Hold briefly at waypoint
    if HOLD_AT_WAYPOINT_S > 0:
        time.sleep(HOLD_AT_WAYPOINT_S)

    return converged


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
names = list(REACHABLE_TARGETS.keys())

print("\n" + "="*65)
print("  MULTI-TARGET CLIK TOUR")
print("  Home → P1 → P2 → ... → Home  (no return between points)")
print("="*65)
print("\nAvailable targets:")
for i, name in enumerate(names):
    t    = REACHABLE_TARGETS[name]
    desc = TARGET_DESCRIPTION.get(name, "")
    print(f"  [{i+1:2d}] {name:<16}  "
          f"[{t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f}]  {desc}")

print()
print("Enter target numbers separated by spaces (e.g.  1 3 4 2 5)")
print("Or press Enter for a default demo tour: 2 3 4 5 6")
raw = input("Targets: ").strip()

if raw == "":
    chosen_indices = [1, 2, 3, 4, 5]   # 0-based: reach_out_mid … right_low_out
else:
    chosen_indices = []
    for tok in raw.split():
        try:
            idx = int(tok) - 1          # user types 1-based
            if 0 <= idx < len(names):
                chosen_indices.append(idx)
            else:
                print(f"  Skipping {tok} — out of range")
        except ValueError:
            print(f"  Skipping '{tok}' — not a number")

if not chosen_indices:
    print("No valid targets selected. Exiting.")
    sys.exit(0)

waypoints = [(names[i], REACHABLE_TARGETS[names[i]]) for i in chosen_indices]

print(f"\nTour ({len(waypoints)} waypoints):")
for i, (name, pos) in enumerate(waypoints):
    print(f"  {i+1}. {name}  [{pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}]")

print()
input("Press Enter to start the tour (Ctrl+C to abort at any time)...")

# ── Hardware init ─────────────────────────────────────────────────────────
srv  = ServoDriver(port=PORT)
clik = CLIKController()
srv.connect()

# Send arm to home
print("\nMoving to home position...")
srv.send_all(srv.angles_to_counts(HOME_ANGLES))
time.sleep(2.5)
print(f"Home FK: {fk_position(clik.q).round(4)}\n")

# ── Tour ──────────────────────────────────────────────────────────────────
results = []
try:
    for wp_num, (name, target) in enumerate(waypoints, start=1):
        ok = move_to(target, name, clik, srv, wp_num, len(waypoints))
        results.append((name, ok))

except KeyboardInterrupt:
    print("\n\nAborted by user.")

# ── Summary ───────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print("  TOUR SUMMARY")
print(f"{'='*65}")
for name, ok in results:
    status = "✓ converged" if ok else "⚠ timeout"
    print(f"  {status}  {name}")

# ── Return home ───────────────────────────────────────────────────────────
print()
input("Press Enter to return home and disconnect...")
clik.reset()
srv.re_enable_torque()
srv.send_all(srv.angles_to_counts(HOME_ANGLES))
time.sleep(2.0)
srv.disconnect()
print("Done.")