"""
eye_in_hand.py  —  RealSense D435i wrapper for eye-in-hand visual servoing.

THE BUG THAT CAUSED REPELLING — FIXED HERE:
─────────────────────────────────────────────────────────────────────────────
The DH chain for this robot has tool Z pointing UPWARD at home
(T05 Z-col = [+0.22, -0.02, +0.97] — nearly straight up).

The original code set T_tip_to_cam = identity rotation, which means the
camera frame was aligned WITH the tool frame. So camera Z also pointed UP.

A table object at [0.15, 0.0, 0.05] appears at Z_cam = -0.18m (NEGATIVE),
meaning the object is mathematically BEHIND the camera. camera_to_base()
then places the CLIK target behind the arm, so CLIK drives AWAY.

FIX: Set T_tip_to_cam rotation = Rx(180°):
    [[1,  0,  0],
     [0, -1,  0],
     [0,  0, -1]]

This flips the camera Y and Z axes relative to the tool frame.
Physical meaning: the camera lens points in the -tool_Z direction,
which for this DH chain points DOWNWARD toward the workspace.

After fix: same table object gives Z_cam = +0.18m (positive, VISIBLE).
camera_to_base() correctly places the target IN FRONT of the arm.
CLIK now drives TOWARD the object. Repelling eliminated.

The translation offset (camera behind tip) is UNCHANGED: T[2,3] = -0.115m.
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
from collections import deque

try:
    import pyrealsense2 as rs
    _RS_OK = True
except ImportError:
    _RS_OK = False

from forward_kinematics import fk_T05

# Camera physical offset from gripper tip (along tool Z axis, behind tip)
CAM_OFFSET_M = 0.115   # 11.5cm — your measured mount distance

# Temporal depth filter: median over this many frames
DEPTH_BUF_LEN = 5

# Depth limits
DEPTH_MIN_M = 0.08
DEPTH_MAX_M = 1.20

# Patch half-size for depth sampling
DEPTH_PATCH = 4


class EyeInHand:
    """
    Manages the D435i and converts detections to robot-frame 3D points.
    """

    def __init__(self, simulate: bool = False):
        self.simulate  = simulate or (not _RS_OK)
        self._pipeline = None
        self._align    = None

        # Intrinsics — overridden from device at start()
        self.fx   = 462.1
        self.fy   = 617.2
        self.cx   = 320.0
        self.cy   = 240.0
        self.W    = 640
        self.H    = 480

        # Depth filter state
        self._depth_buf   = deque(maxlen=DEPTH_BUF_LEN)
        self._smooth_z    = None

        # ── T_tip_to_cam: camera pose relative to gripper tip ──────────────
        # Camera is mounted on the wrist rotation motor, 11.5cm behind the
        # gripper tip, lens pointing TOWARD the workspace (forward/down).
        #
        # With this DH chain, tool Z at home points mostly UP (+0.97).
        # The camera lens points in the -tool_Z direction (downward toward
        # the table). Without a rotation fix the camera frame has Z pointing
        # UP → objects on the table appear at negative Z_cam → CLIK target
        # is placed behind the arm → arm drives AWAY (the repelling bug).
        #
        # FIX — rotation Rx(180°) = diag([1, -1, -1]):
        #   Camera X  =  +tool X   (unchanged)
        #   Camera Y  =  -tool Y   (flipped)
        #   Camera Z  =  -tool Z   (flipped: now points toward workspace)
        #
        # After fix: object on table → Z_cam positive → correct CLIK target.
        # X tracking may still be mirrored — tune PIXEL_SIGN_U in visual_servo.py
        # if horizontal direction is wrong (set to -1).

        R_tip_to_cam = np.array([
            [ 1,  0,  0],   # camera X = tool X
            [ 0, -1,  0],   # camera Y = -tool Y
            [ 0,  0, -1],   # camera Z = -tool Z  (lens points toward workspace)
        ], dtype=float)

        self._T_tip_to_cam = np.eye(4, dtype=float)
        self._T_tip_to_cam[:3, :3] = R_tip_to_cam
        self._T_tip_to_cam[2, 3]   = -CAM_OFFSET_M   # camera behind tip along tool Z

    # ── Lifecycle ───────────────────────────────────────────────────────────

    def start(self):
        if self.simulate:
            print("[EyeInHand] SIMULATE mode — no camera.")
            return
        if not _RS_OK:
            print("[EyeInHand] pyrealsense2 not found — simulate mode.")
            self.simulate = True
            return

        self._pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.W, self.H, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, self.W, self.H, rs.format.z16,  30)
        profile = self._pipeline.start(cfg)
        self._align = rs.align(rs.stream.color)

        intr = (profile
                .get_stream(rs.stream.color)
                .as_video_stream_profile()
                .get_intrinsics())
        self.fx = intr.fx
        self.fy = intr.fy
        self.cx = intr.ppx
        self.cy = intr.ppy
        print(f"[EyeInHand] D435i started. "
              f"fx={self.fx:.1f} fy={self.fy:.1f} "
              f"cx={self.cx:.1f} cy={self.cy:.1f}")
        print("[EyeInHand] Warming up camera...")
        for _ in range(30):
            try:
                self._pipeline.wait_for_frames(timeout_ms=2000)
            except Exception:
                pass
        print("[EyeInHand] Ready.")

    def stop(self):
        if not self.simulate and self._pipeline:
            self._pipeline.stop()

    # ── Frame grab ──────────────────────────────────────────────────────────

    def grab(self):
        """
        Returns (color_bgr_ndarray, depth_metres_ndarray) or (None, None).
        """
        if self.simulate:
            dummy_color = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            dummy_depth = np.full((self.H, self.W), 0.4, dtype=float)
            return dummy_color, dummy_depth

        frames = self._pipeline.wait_for_frames(timeout_ms=2000)
        if not frames:
            return None, None
        aligned     = self._align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, None

        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data()) * depth_frame.get_units()
        return color, depth

    # ── 3D projection ────────────────────────────────────────────────────────

    def pixel_to_camera(self, u: int, v: int,
                         depth_img: np.ndarray) -> np.ndarray | None:
        """
        (u, v) pixel + depth image → 3D point in CAMERA frame [x,y,z] metres.
        Applies spatial + temporal depth filtering.
        Returns None if depth is invalid.
        """
        h, w = depth_img.shape
        r    = DEPTH_PATCH
        x0, x1 = max(0, u-r), min(w, u+r+1)
        y0, y1 = max(0, v-r), min(h, v+r+1)
        patch  = depth_img[y0:y1, x0:x1]
        valid  = patch[(patch > DEPTH_MIN_M) & (patch < DEPTH_MAX_M)]
        if valid.size < 3:
            return None

        z_raw = float(np.median(valid))

        self._depth_buf.append(z_raw)
        z = float(np.median(self._depth_buf))
        if self._smooth_z is None:
            self._smooth_z = z
        else:
            self._smooth_z = 0.5 * z + 0.5 * self._smooth_z
        z = self._smooth_z

        x_c = (u - self.cx) / self.fx * z
        y_c = (v - self.cy) / self.fy * z
        return np.array([x_c, y_c, z])

    def camera_to_base(self, p_cam: np.ndarray, q: np.ndarray) -> np.ndarray:
        """
        3D point in camera frame → 3D point in robot BASE frame.

        T_cam_to_base = T05(q) @ T_tip_to_cam
        p_base = T_cam_to_base @ [px, py, pz, 1]

        Called every control cycle — automatically updates as arm moves.
        No static extrinsic calibration required.
        """
        T_tip  = fk_T05(q)
        T_cam  = T_tip @ self._T_tip_to_cam
        p_h    = np.array([*p_cam, 1.0])
        p_base = T_cam @ p_h
        return p_base[:3]

    def reset_depth_filter(self):
        self._depth_buf.clear()
        self._smooth_z = None