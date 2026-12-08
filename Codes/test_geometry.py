"""
test_geometry.py  —  Verify eye-in-hand geometry BEFORE running visual_servo.py

Run this with the arm at HOME and a red object 25cm in front of the gripper.
It prints the estimated object position in robot base frame.
Compare with where you physically placed the object.

If the position is completely wrong, adjust _T_tip_to_cam in eye_in_hand.py.
"""

import cv2
import numpy as np
import sys
sys.path.insert(0, '.')

from eye_in_hand     import EyeInHand
from detector_eih    import RedDetector
from forward_kinematics import fk_position
from config import HOME_ANGLES

eih = EyeInHand()
det = RedDetector()
eih.start()

q = HOME_ANGLES.copy()
p_tip = fk_position(q)
print(f"Arm at HOME. Tip FK position: {p_tip.round(4)} m")
print("Hold a red object ~25cm in front of the gripper tip.")
print("Press SPACE to sample, Q to quit.\n")

try:
    while True:
        color, depth = eih.grab()
        if color is None:
            continue

        u, v, mask = det.detect(color)
        vis = color.copy()

        if u is not None:
            cv2.circle(vis, (u, v), 10, (0, 255, 0), 2)
            p_cam = eih.pixel_to_camera(u, v, depth)
            if p_cam is not None:
                p_base = eih.camera_to_base(p_cam, q)
                cv2.putText(vis, f"cam: [{p_cam[0]:+.3f},{p_cam[1]:+.3f},{p_cam[2]:+.3f}]",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)
                cv2.putText(vis, f"base: [{p_base[0]:+.3f},{p_base[1]:+.3f},{p_base[2]:+.3f}]",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,180), 2)
        else:
            cv2.putText(vis, "NO RED DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        cv2.putText(vis, "SPACE=sample  Q=quit", (10, vis.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)
        cv2.imshow("Geometry Test", vis)
        cv2.imshow("Mask", mask if mask is not None
                   else np.zeros((480,640), np.uint8))

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            if u is not None:
                p_cam  = eih.pixel_to_camera(u, v, depth)
                p_base = eih.camera_to_base(p_cam, q) if p_cam is not None else None
                print(f"Pixel:       ({u}, {v})")
                print(f"Camera frame: {p_cam}")
                print(f"Base frame:   {p_base}")
                print(f"Tip FK:       {p_tip.round(4)}")
                print()
            else:
                print("No detection at this frame.")
finally:
    eih.stop()
    cv2.destroyAllWindows()