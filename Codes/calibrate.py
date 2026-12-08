"""
calibrate.py — Camera-to-robot calibration (eye-to-hand, fixed camera)

REWRITTEN to use the EXACT same CLIK loop as test_clik_no_camera.py.
That is the only version proven to lift the shoulder correctly.

ROOT CAUSES OF PREVIOUS FAILURES FIXED HERE:
─────────────────────────────────────────────────────────────────────────────
FIX 1 — Shoulder not lifting (main physical bug):
  The previous calibrate.py called move_via_clik() as a black-box function.
  Inside it, the stuck-detection used hold_counts.get(2, 0) on a dict that
  was never correctly populated during early steps, so the shoulder-remap
  and re-enable-torque branches never fired.
  FIX: Copy the EXACT step-loop from test_clik_no_camera.py verbatim —
       same variable names, same stuck_count logic, same counts[2] access,
       same re_enable_torque call. No wrapper function.

FIX 2 — Many targets giving same end-effector position:
  Old targets were all within a 6cm XY ball (mid/high/low centre-line
  positions). CLIK converges them all to the same joint solution because
  the null-space preferred angles pull q1 toward 90° every time.
  FIX: Targets now defined by EXPLICIT joint angles (q1,q2,q3) first,
       FK computed from those angles — so positions are guaranteed
       distinct physically. Base angles span 55°→125° so camera sees
       gripper moving clearly left and right.

FIX 3 — FK mismatch: clik.q vs q_servo:
  clik.step() returns gravity-compensated angles (q_servo). clik.q is
  the internal state BEFORE gravity offset. fk_position(clik.q) is NOT
  where the arm physically is. Old code used fk_position(clik.q) as the
  robot ground truth → systematic 1-4cm error correlated across all points.
  FIX: p_robot = fk_position(q_servo_last) where q_servo_last is the
       actual angles commanded to the servos.

FIX 4 — Only 5 frames averaged at capture:
  FIX: 60-frame temporal accumulation with IQR outlier rejection and
       a 12mm variance gate. Also a 1.5s settle delay after convergence.

SETUP:
  - Camera fixed, not moving during or after calibration
  - Small red sticker on gripper tip
  - Run once, get calibration.npy
"""

import time
import numpy as np
import cv2
import sys
sys.path.insert(0, '.')

try:
    import pyrealsense2 as rs
except ImportError:
    print("ERROR: pyrealsense2 not found.")
    sys.exit(1)

from servo_driver       import ServoDriver
from clik_controller    import CLIKController
from forward_kinematics import fk_position
from config             import HOME_ANGLES, ANGLE_RANGES, SERVO_LIMITS

# ── Settings (match test_clik_no_camera.py exactly) ───────────────────────
PORT        = 'COM3'
MAX_STEPS   = 400
PRINT_EVERY = 10
DT          = 0.05          # seconds per CLIK step

# Capture settings
DEPTH_PATCH    = 11         # pixel half-width for depth patch
CAPTURE_FRAMES = 60         # frames to accumulate per capture (~2s at 30fps)
DEPTH_MIN_M    = 0.15
DEPTH_MAX_M    = 2.00
DEPTH_STD_GATE = 0.012      # max Z stddev to accept (12mm)
MAX_RETRIES    = 3
SETTLE_DELAY   = 1.5        # seconds to wait after convergence before capture
DEPTH_SCALE    = 1.04       # RealSense near-range bias correction
STABILITY_WIN  = 20         # frames for rolling stddev display
MIN_POINTS     = 5          # minimum captures to solve


# ── Calibration targets — defined by JOINT ANGLES, not guessed XY ─────────
# Each target is derived from explicit q1,q2,q3 so FK is exact and positions
# are guaranteed to be physically different.
#
# Rule: adjacent targets differ by >=25deg on q1 OR >=15deg on q2 so the arm
# makes a clearly VISIBLE movement. This prevents CLIK from landing on the
# same joint solution for multiple targets.
#
# Shoulder counts all <= 1095 (safe low-torque range, same as test targets).
# q2 >= 20deg everywhere — avoids near-singular Jacobian.
#
#  Name          q1deg  q2deg  q3deg  shldr_cnt
#  center_mid     90     35     15      781
#  left_mid       60     35     15      781
#  right_mid     120     35     15      781
#  center_low     90     20     10      500
#  left_low       65     20     10      500
#  right_low     115     20     10      500
#  center_high    90     50     20     1050
#  left_high      55     45     15      958

def _fk_from_joints(q1_deg, q2_deg, q3_deg):
    """Return FK position for given joint angles (degrees). q4 = -(q2+q3)."""
    q = np.array([
        np.radians(q1_deg),
        np.radians(q2_deg),
        np.radians(q3_deg),
        np.radians(-(q2_deg + q3_deg)),
        np.radians(0.0),
    ])
    lo = np.array([ANGLE_RANGES[i+1][0] for i in range(5)])
    hi = np.array([ANGLE_RANGES[i+1][1] for i in range(5)])
    q  = np.clip(q, lo, hi)
    return fk_position(q)


# Build targets at runtime so FK positions are exact for THIS robot's DH params
_RAW_TARGETS = [
    ("center_mid",   90,  35, 15),
    ("left_mid",     60,  35, 15),
    ("right_mid",   120,  35, 15),
    ("center_low",   90,  20, 10),
    ("left_low",     65,  20, 10),
    ("right_low",   115,  20, 10),
    ("center_high",  90,  50, 20),
    ("left_high",    55,  45, 15),
]

CALIB_TARGETS = []
for (name, q1d, q2d, q3d) in _RAW_TARGETS:
    pos = _fk_from_joints(q1d, q2d, q3d)
    CALIB_TARGETS.append((name, pos, q1d, q2d, q3d))


# ── RealSense init ─────────────────────────────────────────────────────────
def init_camera():
    pipeline  = rs.pipeline()
    cfg       = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16,  30)
    profile   = pipeline.start(cfg)
    temporal  = rs.temporal_filter()
    spatial   = rs.spatial_filter()
    hole_fill = rs.hole_filling_filter()
    align     = rs.align(rs.stream.color)
    intr      = (profile.get_stream(rs.stream.color)
                         .as_video_stream_profile()
                         .get_intrinsics())
    print("[Camera] Warming up (2s)...")
    for _ in range(60):
        pipeline.wait_for_frames()
    print(f"[Camera] fx={intr.fx:.1f} fy={intr.fy:.1f} "
          f"cx={intr.ppx:.1f} cy={intr.ppy:.1f}")
    return (pipeline, align, temporal, spatial, hole_fill,
            intr.fx, intr.fy, intr.ppx, intr.ppy)


# ── Depth helpers ──────────────────────────────────────────────────────────
def _apply_filters(df, temporal, spatial, hole_fill):
    df = temporal.process(df)
    df = spatial.process(df)
    df = hole_fill.process(df)
    return df


def _patch_depth(depth_frame, px, py):
    arr   = np.asanyarray(depth_frame.get_data())
    patch = arr[max(0, py-DEPTH_PATCH): py+DEPTH_PATCH+1,
                max(0, px-DEPTH_PATCH): px+DEPTH_PATCH+1]
    vals  = patch[patch > 0].astype(float) * 0.001
    return vals[(vals >= DEPTH_MIN_M) & (vals <= DEPTH_MAX_M)]


def _iqr_filter(arr):
    if len(arr) < 4:
        return arr
    q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
    iqr = q3 - q1
    return arr[(arr >= q1 - 1.5*iqr) & (arr <= q3 + 1.5*iqr)]


# ── Red marker detection ───────────────────────────────────────────────────
def _detect_pixel(color_frame):
    img  = np.asanyarray(color_frame.get_data())
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1   = cv2.inRange(hsv, np.array([0,   120, 70]), np.array([ 10, 255, 255]))
    m2   = cv2.inRange(hsv, np.array([165, 120, 70]), np.array([180, 255, 255]))
    mask = cv2.morphologyEx(cv2.bitwise_or(m1, m2),
                            cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c    = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 100:
        return None
    M  = cv2.moments(c)
    return int(M['m10']/M['m00']), int(M['m01']/M['m00']), area


def detect_live(color_frame, depth_frame, temporal, spatial, hole_fill,
                fx, fy, cx, cy):
    """Single-frame detection for HUD loop."""
    df  = _apply_filters(depth_frame, temporal, spatial, hole_fill)
    img = np.asanyarray(color_frame.get_data())
    vis = img.copy()
    det = _detect_pixel(color_frame)
    if det is None:
        cv2.putText(vis, "NO MARKER", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        return None, vis, None
    px, py, area = det
    vals = _patch_depth(df, px, py)
    if len(vals) < 4:
        cv2.circle(vis, (px,py), 12, (0,165,255), 2)
        cv2.putText(vis, "Marker — no depth!", (10,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2)
        return None, vis, None
    z   = float(np.median(vals)) * DEPTH_SCALE
    x3d = (px - cx) / fx * z
    y3d = (py - cy) / fy * z
    p3d = np.array([x3d, y3d, z])
    cv2.circle(vis, (px,py), 14, (0,255,0),  2)
    cv2.circle(vis, (px,py),  3, (0,255,0), -1)
    cv2.putText(vis, f"cam=[{x3d:.3f},{y3d:.3f},{z:.3f}]m",
                (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)
    return p3d, vis, z


def capture_3d_robust(pipeline, align, temporal, spatial, hole_fill,
                      fx, fy, cx, cy):
    """60-frame accumulation with IQR + variance gate."""
    x_vals, y_vals, z_vals = [], [], []
    seen = 0
    while seen < CAPTURE_FRAMES:
        frames  = pipeline.wait_for_frames()
        aligned = align.process(frames)
        cf = aligned.get_color_frame()
        df = aligned.get_depth_frame()
        if not cf or not df:
            continue
        df  = _apply_filters(df, temporal, spatial, hole_fill)
        det = _detect_pixel(cf)
        seen += 1
        if det is None:
            continue
        px, py, _ = det
        vals = _patch_depth(df, px, py)
        if len(vals) < 4:
            continue
        z = float(np.median(vals)) * DEPTH_SCALE
        x_vals.append((px - cx) / fx * z)
        y_vals.append((py - cy) / fy * z)
        z_vals.append(z)

    if len(z_vals) < CAPTURE_FRAMES // 2:
        return None
    z_arr   = np.array(z_vals)
    z_clean = _iqr_filter(z_arr)
    if len(z_clean) < 5:
        return None
    z_std = float(np.std(z_clean))
    if z_std > DEPTH_STD_GATE:
        return None
    keep  = (z_arr >= z_clean.min()) & (z_arr <= z_clean.max())
    point = np.array([float(np.median(np.array(x_vals)[keep])),
                      float(np.median(np.array(y_vals)[keep])),
                      float(np.median(z_clean))])
    return point, z_std, int(len(z_clean))


class DepthMeter:
    def __init__(self):
        self._buf = []; self.std = 999.0; self.stable = False
    def update(self, z):
        self._buf.append(z)
        if len(self._buf) > STABILITY_WIN:
            self._buf.pop(0)
        if len(self._buf) >= 5:
            self.std    = float(np.std(self._buf))
            self.stable = self.std < DEPTH_STD_GATE
        else:
            self.std = 999.0; self.stable = False
    def reset(self):
        self._buf.clear(); self.std = 999.0; self.stable = False


# ── SVD solve ──────────────────────────────────────────────────────────────
def solve_transform(cam_pts, robot_pts):
    A, B  = np.array(cam_pts), np.array(robot_pts)
    mu_a, mu_b = A.mean(0), B.mean(0)
    H    = (A - mu_a).T @ (B - mu_b)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = mu_b - R @ mu_a
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = t
    return T


def reprojection_errors(cam_pts, robot_pts, T):
    return np.array([
        np.linalg.norm((T @ np.append(cp,1.))[:3] - rp)
        for cp, rp in zip(cam_pts, robot_pts)
    ])


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n" + "="*65)
    print("  CAMERA-ROBOT CALIBRATION")
    print("="*65)
    print()
    print("Calibration targets (FK computed from explicit joint angles):")
    for name, pos, q1d, q2d, q3d in CALIB_TARGETS:
        print(f"  {name:<14} q=[{q1d:3d},{q2d:3d},{q3d:3d}]deg  "
              f"FK=[{pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}]m")
    print()
    print("CONTROLS:  SPACE=capture  S=skip  Q=quit early")
    print()
    input("Press ENTER to begin...")

    (pipeline, align, temporal, spatial, hole_fill,
     fx, fy, cx, cy) = init_camera()

    srv  = ServoDriver(port=PORT)
    clik = CLIKController()
    srv.connect()
    time.sleep(0.5)

    print("\nMoving to home...")
    srv.send_all(srv.angles_to_counts(HOME_ANGLES))
    time.sleep(2.0)

    cam_points   = []
    robot_points = []
    key          = 0
    meter        = DepthMeter()

    for i, (name, target, q1d, q2d, q3d) in enumerate(CALIB_TARGETS):

        print(f"\n{'='*65}")
        print(f"  Position {i+1}/{len(CALIB_TARGETS)}: {name}")
        print(f"  Joints: q1={q1d}deg q2={q2d}deg q3={q3d}deg")
        print(f"  Target FK: [{target[0]:+.3f},{target[1]:+.3f},{target[2]:+.3f}]m")
        print(f"  Home FK:   {fk_position(clik.q).round(4)}")
        print(f"  Distance:  {clik.get_error_norm(target)*100:.1f} cm")
        print(f"{'='*65}")
        print()
        print(f"{'Step':>4} | {'err cm':>6} | {'shldr cnt':>9} | {'elbow cnt':>9} | "
              f"{'wrist cnt':>9} | {'q2 deg':>6} | FK position")
        print("-"*80)

        # ── EXACT CLIK LOOP FROM test_clik_no_camera.py ──────────────────
        stuck_count  = 0
        prev_err     = 999.0
        q_servo_last = clik.q.copy()   # tracks actual gravity-comp angles sent

        for step in range(MAX_STEPS):
            q_servo = clik.step(target)

            # Shoulder remap only after arm has had time to settle (step > 50)
            if step > 50:
                q_servo = clik.apply_shoulder_remap_if_needed(q_servo)

            counts = srv.angles_to_counts(q_servo)
            srv.send_all(counts)
            q_servo_last = q_servo.copy()   # save what was actually commanded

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
                s_cnt  = counts[2]   # shoulder servo ID 2
                e_cnt  = counts[3]   # elbow   servo ID 3
                w_cnt  = counts[4]   # wrist   servo ID 4
                q2_deg = np.degrees(clik.q[1])
                remap_flag = " <- REMAP" if clik._remap_active else ""
                print(f"{step:4d} | {err*100:6.1f} | {s_cnt:9d} | {e_cnt:9d} | "
                      f"{w_cnt:9d} | {q2_deg:6.1f} | "
                      f"[{p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}]{remap_flag}")

            # Shoulder struggle detection — exactly as in test_clik_no_camera.py
            if stuck_count == 30:
                shldr_cnt = counts[2]
                print(f"\n{'='*65}")
                if shldr_cnt > 1150:
                    print(f"  STUCK + shoulder in HIGH range (count={shldr_cnt})")
                    print(f"  Triggering base-rotation remap now...")
                    q_servo      = clik.apply_shoulder_remap_if_needed(q_servo)
                    counts       = srv.angles_to_counts(q_servo)
                    q_servo_last = q_servo.copy()
                    srv.send_all(counts)
                else:
                    print(f"  STUCK - re-enabling torque "
                          f"(shoulder count={shldr_cnt}, OK range)")
                    srv.re_enable_torque()
                print("  Diagnostic:")
                clik.diagnose(target)
                print(f"{'='*65}\n")
                stuck_count = 0

            if clik.is_converged(target):
                p = fk_position(clik.q)
                print(f"\n{'='*65}")
                print(f"  CONVERGED at step {step}!  error={err*100:.1f}cm")
                print(f"  FK_internal: [{p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}]")
                p_servo = fk_position(q_servo_last)
                print(f"  FK_servo:    [{p_servo[0]:+.3f},{p_servo[1]:+.3f},"
                      f"{p_servo[2]:+.3f}]  <- used as robot ground truth")
                fc = srv.angles_to_counts(clik.q)
                print(f"  Counts: base={fc[1]} shldr={fc[2]} "
                      f"elbow={fc[3]} wrist={fc[4]}")
                print(f"  Remap active: {clik._remap_active}")
                print(f"{'='*65}")
                break

            time.sleep(DT)

        # ── End of CLIK loop ───────────────────────────────────────────────
        # Use FK of ACTUAL servo angles (gravity-compensated) as robot truth
        # NOT fk_position(clik.q) which is the pre-compensation internal state
        p_robot     = fk_position(q_servo_last)
        hold_counts = srv.angles_to_counts(q_servo_last)

        final_err = clik.get_error_norm(target)
        print(f"\n  Robot ground truth (FK_servo): "
              f"[{p_robot[0]:+.3f},{p_robot[1]:+.3f},{p_robot[2]:+.3f}]m")
        print(f"  CLIK residual: {final_err*100:.1f}cm")
        if final_err > 0.012:
            print(f"  WARNING: error > 1.2cm — consider pressing S to skip")

        print(f"\n  Waiting {SETTLE_DELAY}s for arm to physically settle...")
        time.sleep(SETTLE_DELAY)

        meter.reset()
        print()
        print("  -> Arm holding. Watch stability meter in window.")
        print("  -> Wait for GREEN STABLE, then press SPACE.")
        print("  -> SPACE=capture  S=skip  Q=quit")

        captured    = False
        last_resend = time.time()

        while not captured:
            # Resend hold command — prevents gravity sag
            if time.time() - last_resend > 0.15:
                srv.send_all(hold_counts)
                last_resend = time.time()

            frames  = pipeline.wait_for_frames()
            aligned = align.process(frames)
            cf      = aligned.get_color_frame()
            df      = aligned.get_depth_frame()
            if not cf or not df:
                continue

            p3d_live, vis, z_raw = detect_live(
                cf, df, temporal, spatial, hole_fill, fx, fy, cx, cy)

            if z_raw is not None:
                meter.update(z_raw)

            # ── HUD ───────────────────────────────────────────────────────
            cv2.putText(vis,
                        f"Pos {i+1}/{len(CALIB_TARGETS)}: {name}  "
                        f"q=[{q1d},{q2d},{q3d}]deg",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            mc = (0,255,0) if p3d_live is not None else (0,0,255)
            mt = "MARKER DETECTED" if p3d_live is not None else "NO MARKER"
            cv2.putText(vis, mt, (10,56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, mc, 2)

            if meter.std < 900:
                sc = (0,255,0) if meter.stable else (0,80,255)
                st = (f"STABLE std={meter.std*1000:.1f}mm  <- press SPACE"
                      if meter.stable
                      else f"UNSTABLE std={meter.std*1000:.1f}mm  wait...")
            else:
                sc = (120,120,120); st = "Accumulating depth..."
            cv2.putText(vis, st, (10,82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, sc, 2)

            if z_raw is not None:
                ok = DEPTH_MIN_M <= z_raw <= DEPTH_MAX_M
                dc = (0,255,0) if ok else (0,0,255)
                dw = "" if ok else " OUT-OF-RANGE!"
                cv2.putText(vis, f"Depth: {z_raw*100:.1f}cm{dw}",
                            (10,106), cv2.FONT_HERSHEY_SIMPLEX, 0.48, dc, 2)

            sc2 = hold_counts.get(2, 0)
            cv2.putText(vis,
                        f"FK_servo:[{p_robot[0]:+.3f},{p_robot[1]:+.3f},"
                        f"{p_robot[2]:+.3f}]  shldr={sc2}",
                        (10,448), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200,200,0), 1)
            cv2.putText(vis,
                        f"Captured:{len(cam_points)}/{len(CALIB_TARGETS)}  "
                        f"CLIK_err={final_err*100:.1f}cm",
                        (10,470), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,160,160), 1)

            cv2.imshow("Calibration", vis)
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q'):
                print("\nQuitting early...")
                captured = True

            elif key == ord('s'):
                print(f"  Skipped position {i+1}")
                captured = True

            elif key == ord(' '):
                if p3d_live is None:
                    print("  No marker — try again")
                elif not meter.stable:
                    print(f"  Depth unstable (std={meter.std*1000:.1f}mm) "
                          f"— wait for green STABLE")
                else:
                    success = False
                    for attempt in range(MAX_RETRIES):
                        lbl = f"  retry {attempt}" if attempt else ""
                        print(f"  Capturing {CAPTURE_FRAMES} frames (~2s){lbl}...")
                        result = capture_3d_robust(
                            pipeline, align, temporal, spatial, hole_fill,
                            fx, fy, cx, cy)
                        if result is None:
                            print(f"  Variance gate failed — "
                                  f"retry ({attempt+1}/{MAX_RETRIES})")
                            time.sleep(0.5)
                        else:
                            p3d_avg, z_std, n = result
                            cam_points.append(p3d_avg)
                            robot_points.append(p_robot.copy())
                            print(f"  Captured ({n}/{CAPTURE_FRAMES} frames, "
                                  f"stdZ={z_std*1000:.1f}mm)")
                            print(f"    cam   = [{p3d_avg[0]:+.4f},"
                                  f"{p3d_avg[1]:+.4f},{p3d_avg[2]:+.4f}]")
                            print(f"    robot = [{p_robot[0]:+.4f},"
                                  f"{p_robot[1]:+.4f},{p_robot[2]:+.4f}]")
                            success = True
                            break
                    if not success:
                        print(f"  All retries failed — depth too noisy.")
                    else:
                        captured = True

            if key == ord('q'):
                break

        # Return home and reset CLIK between positions
        clik.reset()
        srv.re_enable_torque()
        srv.send_all(srv.angles_to_counts(HOME_ANGLES))
        time.sleep(2.0)

        if key == ord('q'):
            print("Quitting.")
            break

    cv2.destroyAllWindows()
    pipeline.stop()

    print(f"\n{'='*65}")
    print(f"Collected {len(cam_points)} point pairs.")

    if len(cam_points) < MIN_POINTS:
        print(f"Need {MIN_POINTS}, got {len(cam_points)}. Re-run.")
        srv.disconnect()
        sys.exit(1)

    # ── SVD conditioning check ─────────────────────────────────────────────
    A  = np.array(cam_points, dtype=float)
    A -= A.mean(0)
    _, S_svd, _ = np.linalg.svd(A)
    print(f"\nCamera-frame SVD singular values: {S_svd.round(4)}")
    cond = S_svd[0] / (S_svd[2] + 1e-9)
    if cond > 20:
        print(f"  WARNING: condition ratio {cond:.1f} > 20 — nearly planar point cloud.")
        print(f"  Add more targets with greater left/right base rotation spread.")
    else:
        print(f"  SVD condition ratio: {cond:.1f}  <- OK (< 20)")

    # ── Solve ──────────────────────────────────────────────────────────────
    T = solve_transform(cam_points, robot_points)
    print(f"\nT_cam_to_robot =\n{np.round(T, 5)}")

    # ── Reprojection errors + outlier flag ─────────────────────────────────
    errors = reprojection_errors(cam_points, robot_points, T)
    print("\nReprojection errors:")
    med = np.median(errors)
    mad = np.median(np.abs(errors - med)) + 1e-9
    thr = med + 3.0 * mad
    good_idx = []
    for j, e in enumerate(errors):
        flag = " <- OUTLIER" if e > thr else ""
        print(f"  Point {j+1}: {e*100:.1f} cm{flag}")
        if e <= thr:
            good_idx.append(j)

    mean_err = float(np.mean(errors))
    max_err  = float(np.max(errors))
    print(f"\n  Mean: {mean_err*100:.1f} cm   Max: {max_err*100:.1f} cm")

    # Re-solve without outliers if helpful
    if len(good_idx) < len(cam_points) and len(good_idx) >= MIN_POINTS:
        print(f"\n  Re-solving without {len(cam_points)-len(good_idx)} outlier(s)...")
        cc = [cam_points[j]   for j in good_idx]
        rc = [robot_points[j] for j in good_idx]
        T2  = solve_transform(cc, rc)
        e2  = reprojection_errors(cc, rc, T2)
        m2, mx2 = float(np.mean(e2)), float(np.max(e2))
        print(f"  After removal: mean={m2*100:.1f}cm  max={mx2*100:.1f}cm")
        if m2 < mean_err:
            print("  Using outlier-cleaned solution.")
            T = T2; mean_err = m2; max_err = mx2

    if mean_err < 0.010:
        verdict = "EXCELLENT"
    elif mean_err < 0.018:
        verdict = "GOOD — ready for pick-and-place"
    elif mean_err < 0.030:
        verdict = "OK — consider re-running"
    else:
        verdict = "POOR — see notes below"
    print(f"  Result: {verdict}")

    if mean_err < 0.030:
        np.save('calibration.npy', T)
        print(f"\n  Saved -> calibration.npy")
        print("  Usage:")
        print("    T = np.load('calibration.npy')")
        print("    p_robot = (T @ np.append(p_cam, 1.0))[:3]")
    else:
        print("\n  Remaining error causes (in order of likelihood):")
        print("  1. Sticker not at exact gripper tip — reposition and re-run")
        print("  2. SVD conditioning poor — check ratio above")
        print("     If > 20: targets need more lateral (left/right) spread")
        print("  3. Camera moved between captures")
        print("  4. CLIK residual > 1.2cm on multiple points")
        print("     — increase MAX_STEPS at top of file and re-run")

    srv.disconnect()