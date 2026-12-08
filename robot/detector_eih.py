"""
detector_eih.py  —  Bright RED CIRCULAR object detector for eye-in-hand visual servoing.

CHANGES vs previous version:
  1. TIGHTER HSV — saturation >= 160, value >= 100 → rejects dull/dark reds,
     skin tones, brown wood, dark orange, maroon walls.
  2. CIRCULARITY FILTER — 4πA/P² > CIRC_THRESH rejects rectangles, lines,
     irregular blobs. Only round objects pass.
  3. CONVEXITY FILTER — convex hull area ratio > 0.80, rejects C-shapes,
     cluttered regions.
  4. MIN_AREA raised 200 → 400 px² — rejects tiny noise specks.
  5. Returns enclosing-circle radius so caller can display it correctly.
"""

import cv2
import numpy as np

# ── HSV thresholds — TIGHT: only BRIGHT, SATURATED reds ──────────────────
# Saturation >= 160 kills skin/wood/brown/orange/maroon
# Value      >= 100 kills very dark reds (shadows, deep maroon)
RED_LO1 = np.array([0,   160, 100], dtype=np.uint8)
RED_HI1 = np.array([ 8,  255, 255], dtype=np.uint8)
RED_LO2 = np.array([168, 160, 100], dtype=np.uint8)
RED_HI2 = np.array([180, 255, 255], dtype=np.uint8)

MIN_AREA    = 400     # px² — minimum blob size
CIRC_THRESH = 0.72    # 4πA/P² — 1.0 = perfect circle, 0.72 allows slight oval
CONV_THRESH = 0.80    # convex hull ratio — rejects irregular shapes
MORPH_K     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class RedDetector:
    """
    Detects the largest BRIGHT RED CIRCULAR blob in a BGR image.

    detect(bgr) → (cx, cy, mask) or (None, None, mask)
    Also stores .radius of the detected circle for display.
    """

    def __init__(self):
        self.radius = 0   # radius of last detection in pixels

    def detect(self, bgr: np.ndarray):
        hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Two ranges because red wraps hue 0
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, RED_LO1, RED_HI1),
            cv2.inRange(hsv, RED_LO2, RED_HI2)
        )

        # Morphology: open removes specks, close fills small holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  MORPH_K, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_K, iterations=2)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            self.radius = 0
            return None, None, mask

        # Score each contour: must pass area + circularity + convexity
        best       = None
        best_score = -1.0

        for c in cnts:
            area = cv2.contourArea(c)
            if area < MIN_AREA:
                continue

            # Circularity: 4π·A / P²
            perim = cv2.arcLength(c, True)
            if perim < 1e-3:
                continue
            circularity = 4.0 * np.pi * area / (perim * perim)
            if circularity < CIRC_THRESH:
                continue

            # Convexity: contour area / convex hull area
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area < 1e-3:
                continue
            convexity = area / hull_area
            if convexity < CONV_THRESH:
                continue

            # Score = area * circularity (biggest + roundest wins)
            score = area * circularity
            if score > best_score:
                best_score = score
                best       = c

        if best is None:
            self.radius = 0
            return None, None, mask

        M = cv2.moments(best)
        if M["m00"] == 0:
            self.radius = 0
            return None, None, mask

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        # Store enclosing circle radius for HUD display
        _, r = cv2.minEnclosingCircle(best)
        self.radius = int(r)

        return cx, cy, mask


# ── Standalone tuning tool ────────────────────────────────────────────────
if __name__ == "__main__":
    cap = None
    try:
        import pyrealsense2 as rs
        pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipeline.start(cfg)
        use_rs = True
    except Exception:
        use_rs = False
        cap = cv2.VideoCapture(0)

    det = RedDetector()
    print("Detector tuning — bright red circular objects only.")
    print("Press Q to quit.")

    while True:
        if use_rs:
            frames = pipeline.wait_for_frames()
            frame  = np.asanyarray(frames.get_color_frame().get_data())
        else:
            ret, frame = cap.read()
            if not ret:
                break

        cx, cy, mask = det.detect(frame)
        vis = frame.copy()

        if mask is not None:
            overlay = np.zeros_like(vis)
            overlay[mask > 0] = (0, 180, 0)
            vis = cv2.addWeighted(vis, 0.75, overlay, 0.25, 0)

        if cx is not None:
            cv2.circle(vis, (cx, cy), det.radius, (0, 255, 0), 2)
            cv2.circle(vis, (cx, cy), 4,           (0, 255, 0), -1)
            cv2.putText(vis, f"({cx},{cy}) r={det.radius}px",
                        (cx + det.radius + 4, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(vis, "NO BRIGHT RED CIRCLE", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Detector", vis)
        if mask is not None:
            cv2.imshow("Mask", mask)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    if use_rs:
        pipeline.stop()
    elif cap:
        cap.release()