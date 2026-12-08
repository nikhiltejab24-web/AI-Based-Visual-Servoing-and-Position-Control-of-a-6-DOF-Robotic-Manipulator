"""
CONTROLS:  Q=quit  H=home/re-search  P=pause  D=debug
"""

import argparse
import time
import sys
import numpy as np
import cv2

sys.path.insert(0, '.')

from servo_driver       import ServoDriver
from clik_controller    import CLIKController
from forward_kinematics import fk_position, fk_T05
from config             import HOME_ANGLES, SERVO_LIMITS, ANGLE_RANGES
from eye_in_hand        import EyeInHand, CAM_OFFSET_M
from detector_eih       import RedDetector
from sweep              import SearchSweep

# ── Tuneable parameters ────────────────────────────────────────────────────
DESIRED_DEPTH_M   = 0.20   # camera-to-object distance to hold (metres)
                            # tip reaches object at depth ≈ CAM_OFFSET_M = 0.115m
                            # set 0.20 to stop 8.5cm short of contact
                            # set 0.13 to nearly touch the object

PIXEL_DEAD_ZONE   = 20     # pixels: object must be within this of centre to lock
DEPTH_DEAD_ZONE   = 0.025  # metres: depth tolerance to lock

LOCK_FRAMES_MIN   = 10     # consecutive centred frames before LOCKED

DEPTH_CORR_GAIN   = 0.18   # how fast arm approaches depth target (0=off, 0.15=fast)
                            # raised from 0.08 — was too weak, only base was rotating
                            # if arm oscillates in/out, lower back toward 0.10

# ── Left/right direction sign ──────────────────────────────────────────────
# X_cam is already negated in _compute_centre_target for this wrist-mount
# geometry. PIXEL_SIGN_U is an additional runtime override:
#   +1  = default (X_cam negated once — correct for most wrist mounts)
#   -1  = double-negate X_cam (use if horizontal tracking is STILL mirrored)
PIXEL_SIGN_U = 1   # flip to -1 if left/right tracking direction is wrong

LOOP_HZ           = 20
LOOP_DT           = 1.0 / LOOP_HZ
DEPTH_FALLBACK_FRAMES = 12

# ── States ────────────────────────────────────────────────────────────────
SEARCHING = "SEARCHING"
TRACKING  = "TRACKING"
LOCKED    = "LOCKED"


def run(simulate: bool = False, debug: bool = False):
    print("\n" + "="*60)
    print("  EYE-IN-HAND VISUAL SERVOING")
    print("="*60)
    print(f"  Mode:           {'SIMULATE' if simulate else 'HARDWARE'}")
    print(f"  Desired depth:  {DESIRED_DEPTH_M*100:.0f} cm from camera")
    print(f"  Tip reach:      ~{(DESIRED_DEPTH_M - CAM_OFFSET_M)*100:.0f} cm from object")
    print(f"  Pixel deadzone: +/-{PIXEL_DEAD_ZONE} px")
    print(f"  Depth deadzone: +/-{DEPTH_DEAD_ZONE*100:.1f} cm")
    print(f"  Controls: Q=quit  H=home  P=pause  D=debug")
    print("="*60 + "\n")

    eih   = EyeInHand(simulate=simulate)
    det   = RedDetector()
    srv   = ServoDriver()
    clik  = CLIKController()
    sweep = SearchSweep()

    eih.start()
    if not simulate:
        srv.connect()

    print("Moving to home...")
    if not simulate:
        srv.send_all(srv.angles_to_counts(HOME_ANGLES))
        time.sleep(2.0)
    clik.reset()

    state             = SEARCHING
    ever_acquired     = False
    lock_frames       = 0
    paused            = False
    show_debug        = debug
    acquire_settle    = 0          # frames to wait after first acquisition before CLIK
    ACQUIRE_SETTLE_FRAMES = 8      # hold last sweep counts for this many frames
                                   # prevents the "arm lurches to roof" on first detection

    last_p_cam        = None
    depth_fallback_ct = 0
    last_counts       = srv.angles_to_counts(HOME_ANGLES)

    print(f"State: {state}\n")
    print("Hold red object in front of camera to begin tracking.")
    print()

    try:
        while True:
            t0 = time.time()

            # ── Grab frame ───────────────────────────────────────────────
            color, depth = eih.grab()
            if color is None:
                time.sleep(0.01)
                continue

            # ── Detect red blob ──────────────────────────────────────────
            u, v, mask = det.detect(color)
            blob_found = u is not None

            # ── 3D in camera frame (with depth fallback) ─────────────────
            p_cam_fresh = None
            if blob_found:
                p_cam_fresh = eih.pixel_to_camera(u, v, depth)

            if p_cam_fresh is not None:
                last_p_cam        = p_cam_fresh.copy()
                depth_fallback_ct = 0
                p_cam             = p_cam_fresh
            elif blob_found and last_p_cam is not None and \
                    depth_fallback_ct < DEPTH_FALLBACK_FRAMES:
                depth_fallback_ct += 1
                p_cam = last_p_cam.copy()
            else:
                p_cam = None
                if not blob_found:
                    depth_fallback_ct = 0

            # ── Robot-frame 3D point ─────────────────────────────────────
            p_robot = None
            if p_cam is not None:
                p_robot = eih.camera_to_base(p_cam, clik.q)

            # ── Image-plane errors ───────────────────────────────────────
            IMG_CX    = eih.cx
            IMG_CY    = eih.cy
            px_err_u  = float(PIXEL_SIGN_U * (u - IMG_CX)) if blob_found else None
            px_err_v  = float(v - IMG_CY) if blob_found else None
            depth_err = float(p_cam[2] - DESIRED_DEPTH_M) if p_cam is not None else None

            # ── Centred check ────────────────────────────────────────────
            centred = (blob_found and p_cam is not None
                       and abs(px_err_u) < PIXEL_DEAD_ZONE
                       and abs(px_err_v) < PIXEL_DEAD_ZONE
                       and abs(depth_err) < DEPTH_DEAD_ZONE)

            # ── STATE MACHINE ────────────────────────────────────────────
            if not paused:

                if blob_found and p_robot is not None:
                    if not ever_acquired:
                        ever_acquired  = True
                        acquire_settle = ACQUIRE_SETTLE_FRAMES   # brief hold before CLIK
                        state = TRACKING
                        print(f"[TRACKING] Acquired! cam={np.round(p_cam,3)} px=({u},{v})")
                    elif state == SEARCHING:
                        state = TRACKING

                    if centred:
                        lock_frames += 1
                        if lock_frames >= LOCK_FRAMES_MIN and state != LOCKED:
                            state = LOCKED
                            print(f"[LOCKED]  Centred — holding position")
                    else:
                        if state == LOCKED:
                            lock_frames = max(0, lock_frames - 2)
                            if lock_frames == 0:
                                state = TRACKING
                                print(f"[TRACKING] Drifted — re-centring")
                        else:
                            lock_frames = max(0, lock_frames - 1)
                else:
                    if not ever_acquired:
                        state = SEARCHING

                # ── CONTROL ACTION ───────────────────────────────────────
                if acquire_settle > 0:
                    # Just re-send last counts — hold sweep pose steady
                    # so the arm doesn't lurch on the very first detection frame
                    acquire_settle -= 1
                    if not simulate:
                        srv.send_all(last_counts)
                elif state == TRACKING and p_robot is not None and p_cam is not None:
                    p_target = _compute_centre_target(
                        p_cam, clik.q, eih,
                        DESIRED_DEPTH_M, DEPTH_CORR_GAIN)
                    q_servo  = clik.step(p_target)
                    q_servo  = clik.apply_shoulder_remap_if_needed(q_servo)
                    last_counts = srv.angles_to_counts(q_servo)
                    if not simulate:
                        srv.send_all(last_counts)

                elif state == LOCKED:
                    q_servo = clik._apply_gravity_offset(clik.q)
                    last_counts = srv.angles_to_counts(q_servo)
                    if not simulate:
                        srv.send_all(last_counts)

                elif state == SEARCHING:
                    sweep_target = sweep.next_target(clik.q)
                    if sweep_target is not None:
                        q_servo = clik.step(sweep_target)
                        last_counts = srv.angles_to_counts(q_servo)
                        if not simulate:
                            srv.send_all(last_counts)

                elif ever_acquired and (not blob_found or p_robot is None):
                    if not simulate:
                        srv.send_all(last_counts)

                if clik.should_re_enable_torque() and not simulate:
                    srv.re_enable_torque()

            # ── VISUALISATION ────────────────────────────────────────────
            vis = _draw_hud(color, u, v, mask, state,
                            p_cam, p_robot,
                            px_err_u, px_err_v, depth_err,
                            centred, clik.q, paused, show_debug,
                            depth_fallback_ct, ever_acquired)
            cv2.imshow("Visual Servo", vis)
            if show_debug and mask is not None:
                cv2.imshow("Detection Mask", mask)

            # ── KEYBOARD ────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quit.")
                break
            elif key == ord('h'):
                print("Homing — re-enabling search...")
                clik.reset()
                last_p_cam        = None
                depth_fallback_ct = 0
                ever_acquired     = False
                lock_frames       = 0
                acquire_settle    = 0
                if not simulate:
                    srv.send_all(srv.angles_to_counts(HOME_ANGLES))
                    time.sleep(2.0)
                state = SEARCHING
                sweep.reset()
                print(f"State: {state}")
            elif key == ord('p'):
                paused = not paused
                print(f"{'PAUSED' if paused else 'RESUMED'}")
            elif key == ord('d'):
                show_debug = not show_debug
                if not show_debug:
                    cv2.destroyWindow("Detection Mask")

            elapsed = time.time() - t0
            time.sleep(max(0.001, LOOP_DT - elapsed))

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        print("Shutting down...")
        if not simulate:
            srv.re_enable_torque()
            srv.send_all(srv.angles_to_counts(HOME_ANGLES))
            time.sleep(1.5)
            srv.disconnect()
        eih.stop()
        cv2.destroyAllWindows()
        print("Done.")


# ── CENTRE TARGET ──────────────────────────────────────────────────────────

def _compute_centre_target(p_cam:        np.ndarray,
                            q:            np.ndarray,
                            eih:          object,
                            desired_depth: float,
                            depth_gain:   float) -> np.ndarray:
    """
    Compute 3D CLIK target in robot base frame from camera detection.

    Camera is wrist-mounted with Rx(180°) applied in T_tip_to_cam, so:
      p_cam[0] = X_cam  — lateral (positive = object to camera's right)
      p_cam[1] = Y_cam  — vertical (positive = object below camera centre)
      p_cam[2] = Z_cam  — depth   (positive = object in front of camera)

    Axis remapping for this eye-in-hand geometry (matching the suggestion):
      X_tgt = -X_cam   : negate lateral so arm tracks in the correct direction
                          (without this, arm moves RIGHT when object is LEFT)
      Y_tgt =  Z_cam   : camera depth becomes the forward reach of the arm
      Z_tgt uses +Y_cam : object below camera centre → arm reaches DOWN
                          (sign flipped vs old code which used -Y_cam)

    Steps:
      1. Negate X_cam for correct left/right direction.
      2. Depth correction: slide Z toward DESIRED_DEPTH_M at rate depth_gain.
      3. Rebuild corrected camera-frame point and convert to robot base frame.
         camera_to_base() applies T_tip_to_cam @ fk_T05(q) — handles all
         arm-pose-dependent transforms automatically.
    """
    x_cam = float(p_cam[0])
    y_cam = float(p_cam[1])
    z_cur = float(p_cam[2])

    # ── Eye-in-hand axis correction ────────────────────────────────────────
    # Negate X so lateral tracking direction is correct.
    # PIXEL_SIGN_U in the top of this file provides a runtime override if
    # after testing the horizontal direction is still mirrored (set to -1).
    x_cam_corrected = float(PIXEL_SIGN_U) * (-x_cam)

    # ── Depth correction — creep toward desired_depth ─────────────────────
    # Depth is corrected INDEPENDENTLY of X/Y so that moving closer/farther
    # does not rescale the lateral offsets (which was causing only base to
    # rotate without the arm actually extending toward/away from the object).
    z_target = z_cur + depth_gain * (desired_depth - z_cur)
    z_target = float(np.clip(z_target, 0.05, 1.5))

    # ── Rebuild corrected camera-frame point ───────────────────────────────
    # X and Y keep their CURRENT camera-frame magnitudes (no depth scaling).
    # Only Z moves toward the desired depth each step.
    # This decouples "centre the object in the image" from "move to correct depth".
    p_cam_corrected = np.array([x_cam_corrected,
                                 y_cam,
                                 z_target], dtype=float)

    p_base = eih.camera_to_base(p_cam_corrected, q)
    return p_base


# ── HUD ───────────────────────────────────────────────────────────────────

def _draw_hud(frame, u, v, mask, state, p_cam, p_robot,
              err_u, err_v, depth_err, centred, q,
              paused, debug, depth_fallback_ct, ever_acquired):
    vis = frame.copy()
    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2

    cv2.line(vis, (cx - 20, cy), (cx + 20, cy), (80, 80, 80), 1)
    cv2.line(vis, (cx, cy - 20), (cx, cy + 20), (80, 80, 80), 1)
    cv2.circle(vis, (cx, cy), PIXEL_DEAD_ZONE, (60, 60, 60), 1)

    if u is not None:
        col = (0, 255, 0) if centred else (0, 200, 255)
        if depth_fallback_ct > 0:
            col = (0, 165, 255)
        cv2.circle(vis, (u, v), 14, col, 2)
        cv2.circle(vis, (u, v),  4, col, -1)
        cv2.line(vis,   (u, v), (cx, cy), (80, 80, 200), 1)

    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (400, 170), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, vis, 0.45, 0, vis)

    state_col = {
        SEARCHING: (200, 200,   0),
        TRACKING:  (  0, 255,   0),
        LOCKED:    (  0, 255, 180),
    }.get(state, (255, 255, 255))

    fb_tag = f"  [fallback {depth_fallback_ct}]" if depth_fallback_ct > 0 else ""
    cv2.putText(vis, f"STATE: {state}{fb_tag}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, state_col, 2)

    if p_cam is not None:
        cv2.putText(vis,
                    f"cam:  [{p_cam[0]:+.3f}, {p_cam[1]:+.3f}, {p_cam[2]:+.3f}] m",
                    (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1)

    if err_u is not None:
        dz_str = f"{depth_err:+.3f}" if depth_err is not None else "N/A"
        ux = "OK" if abs(err_u) < PIXEL_DEAD_ZONE else f"{err_u:+.0f}"
        uy = "OK" if abs(err_v) < PIXEL_DEAD_ZONE else f"{err_v:+.0f}"
        cv2.putText(vis,
                    f"px err: u={ux}  v={uy}  dz={dz_str} m",
                    (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1)

    if p_robot is not None:
        cv2.putText(vis,
                    f"robot:[{p_robot[0]:+.3f},{p_robot[1]:+.3f},{p_robot[2]:+.3f}] m",
                    (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1)

    p_ee = fk_position(q)
    cv2.putText(vis,
                f"EE FK:[{p_ee[0]:+.3f},{p_ee[1]:+.3f},{p_ee[2]:+.3f}] m",
                (8, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1)

    bar_col = (0, 220, 80) if centred else (50, 50, 50)
    cv2.rectangle(vis, (8, 122), (380, 138), bar_col, -1 if centred else 1)
    if state == LOCKED:
        bar_txt = "LOCKED — holding position"
    elif centred:
        bar_txt = "centred — locking..."
    else:
        bar_txt = "tracking..." if ever_acquired else "searching..."
    cv2.putText(vis, bar_txt, (12, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 0, 0) if centred else (110, 110, 110), 1)

    if paused:
        cv2.putText(vis, "PAUSED", (w // 2 - 55, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 80, 255), 3)

    cv2.putText(vis, "Q=quit  H=home/re-search  P=pause  D=debug",
                (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (110, 110, 110), 1)
    return vis


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--debug",    action="store_true")
    args = parser.parse_args()
    run(simulate=args.simulate, debug=args.debug)