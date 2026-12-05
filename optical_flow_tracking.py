"""
Optical Flow for Motion Tracking
--------------------------------
1. Sparse optical flow (Lucas-Kanade): tracks Shi-Tomasi corner points between
   consecutive frames and draws tracking lines + arrows (direction & magnitude).
2. Dense optical flow (Farneback): estimates motion for every pixel, draws a
   grid of motion-vector arrows and an HSV color map (hue = direction,
   brightness = magnitude).

Usage:
    python optical_flow_tracking.py                       # webcam, Lucas-Kanade
    python optical_flow_tracking.py --video input.mp4     # video file
    python optical_flow_tracking.py --mode dense          # Farneback dense flow
    python optical_flow_tracking.py --video in.mp4 --output out.mp4

Keys while running:  q / ESC = quit,  r = reset tracked points,  space = pause
Requires: pip install opencv-python numpy
"""

import argparse
import time

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
FEATURE_PARAMS = dict(maxCorners=200, qualityLevel=0.3, minDistance=7, blockSize=7)
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,  # pyramid levels -> handles larger motions
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)
REDETECT_EVERY = 30      # frames between refreshing feature points
MIN_POINTS = 20          # re-detect if fewer points survive
TRAIL_FADE = 0.90        # how quickly tracking lines fade (1.0 = never)
ARROW_SCALE = 3.0        # exaggerate arrows so small motion is visible
MIN_MOTION = 0.5         # pixels; ignore tiny jitter
FLOW_MEDIAN_KSIZE = 5    # dense: median filter size to remove outlier vectors
BRIGHTNESS_PERCENTILE = 99  # dense: colour map brightness scale (ignores outliers)


def magnitude_color(mag, max_mag=20.0):
    """Map motion magnitude to a BGR color: green (slow) -> red (fast)."""
    t = min(mag / max_mag, 1.0)
    return (0, int(255 * (1 - t)), int(255 * t))


def direction_deg(dx, dy):
    """Motion direction in whole degrees, 0-359 (0 = right, 90 = up).

    Rounding happens before the modulo so a tiny negative angle becomes 0,
    not 360.
    """
    return float(round(np.degrees(np.arctan2(-dy, dx))) % 360)


# ---------------------------------------------------------------------------
# Sparse: Lucas-Kanade
# ---------------------------------------------------------------------------
class LucasKanadeTracker:
    def __init__(self, first_frame):
        self.prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        self.points = self._detect(self.prev_gray)
        self.trails = np.zeros_like(first_frame, dtype=np.float32)
        self.frame_idx = 0

    @staticmethod
    def _detect(gray, existing=None):
        """Find corners, dropping any within minDistance of an existing point
        so the same corner is not tracked (and counted) more than once.

        Filtering after detection (rather than masking) keeps the quality
        threshold relative to the strongest corner in the whole image, so
        weak features are not promoted just because strong ones are masked.
        """
        fresh = cv2.goodFeaturesToTrack(gray, mask=None, **FEATURE_PARAMS)
        if fresh is None or existing is None or len(existing) == 0:
            return fresh
        old = existing.reshape(-1, 2)
        new = fresh.reshape(-1, 2)
        dist = np.linalg.norm(new[:, None, :] - old[None, :, :], axis=2).min(axis=1)
        fresh = fresh[dist >= FEATURE_PARAMS["minDistance"]]
        return fresh if len(fresh) > 0 else None

    def reset(self):
        self.points = self._detect(self.prev_gray)
        self.trails[:] = 0

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frame_idx += 1
        vis = frame.copy()
        self.trails *= TRAIL_FADE
        stats = {"points": 0, "avg_mag": 0.0, "avg_dir": None}

        if self.points is not None and len(self.points) > 0:
            new_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.points, None, **LK_PARAMS
            )
            # Backward check for robustness (forward-backward error)
            back_pts, status_b, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, new_pts, None, **LK_PARAMS
            )
            fb_err = np.linalg.norm((self.points - back_pts).reshape(-1, 2), axis=1)
            good = (status.ravel() == 1) & (status_b.ravel() == 1) & (fb_err < 1.0)

            good_new = new_pts[good].reshape(-1, 2)
            good_old = self.points[good].reshape(-1, 2)

            vectors = good_new - good_old
            mags = np.linalg.norm(vectors, axis=1)

            for (x1, y1), (x0, y0), (dx, dy), m in zip(good_new, good_old, vectors, mags):
                color = magnitude_color(m)
                # tracking line (persistent, fading)
                cv2.line(self.trails, (int(x0), int(y0)), (int(x1), int(y1)), color, 2)
                cv2.circle(vis, (int(x1), int(y1)), 3, color, -1)
                if m > MIN_MOTION:
                    tip = (int(x1 + dx * ARROW_SCALE), int(y1 + dy * ARROW_SCALE))
                    cv2.arrowedLine(vis, (int(x1), int(y1)), tip, color, 2, tipLength=0.4)

            moving = mags > MIN_MOTION
            stats["points"] = len(good_new)
            if moving.any():
                mean_vec = vectors[moving].mean(axis=0)
                stats["avg_mag"] = float(mags[moving].mean())
                stats["avg_dir"] = direction_deg(mean_vec[0], mean_vec[1])

            self.points = good_new.reshape(-1, 1, 2)

        # refresh features periodically or when too many were lost
        if (self.points is None or len(self.points) < MIN_POINTS
                or self.frame_idx % REDETECT_EVERY == 0):
            fresh = self._detect(gray, self.points)
            if fresh is not None:
                self.points = fresh if self.points is None or len(self.points) == 0 \
                    else np.vstack([self.points, fresh])[: FEATURE_PARAMS["maxCorners"]]

        self.prev_gray = gray
        vis = cv2.add(vis, self.trails.astype(np.uint8))
        return vis, stats


# ---------------------------------------------------------------------------
# Dense: Farneback
# ---------------------------------------------------------------------------
class DenseFlowTracker:
    def __init__(self, first_frame, step=16):
        self.prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        self.step = step

    def reset(self):
        pass

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3,
            poly_n=5, poly_sigma=1.2, flags=0,
        )
        self.prev_gray = gray

        # Remove isolated spikes (Farneback gives spurious large vectors at
        # sharp corners and in flat regions next to edges).
        flow = np.dstack([cv2.medianBlur(flow[..., i], FLOW_MEDIAN_KSIZE) for i in range(2)])

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # HSV visualization: hue = direction, value = magnitude.
        # Scale brightness to a high percentile of the moving pixels instead of
        # the single largest value, so one outlier does not darken everything.
        moving = mag > MIN_MOTION
        scale = np.percentile(mag[moving], BRIGHTNESS_PERCENTILE) if moving.any() else 1.0
        hsv = np.zeros_like(frame)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(mag / max(scale, MIN_MOTION) * 255, 0, 255).astype(np.uint8)
        flow_color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # arrow grid
        vis = frame.copy()
        h, w = gray.shape
        for y in range(self.step // 2, h, self.step):
            for x in range(self.step // 2, w, self.step):
                dx, dy = flow[y, x]
                m = np.hypot(dx, dy)
                if m > MIN_MOTION:
                    tip = (int(x + dx * ARROW_SCALE), int(y + dy * ARROW_SCALE))
                    cv2.arrowedLine(vis, (x, y), tip, magnitude_color(m), 1, tipLength=0.3)

        stats = {"points": int(moving.sum()), "avg_mag": 0.0, "avg_dir": None}
        if moving.any():
            stats["avg_mag"] = float(mag[moving].mean())
            mean_dx, mean_dy = flow[..., 0][moving].mean(), flow[..., 1][moving].mean()
            stats["avg_dir"] = direction_deg(mean_dx, mean_dy)

        # side-by-side: arrows | color map
        return np.hstack([vis, flow_color]), stats


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def draw_hud(img, stats, mode, fps):
    lines = [
        f"Mode: {'Lucas-Kanade (sparse)' if mode == 'lk' else 'Farneback (dense)'}",
        f"{'Tracked points' if mode == 'lk' else 'Moving pixels'}: {stats['points']}",
        f"Avg magnitude: {stats['avg_mag']:.2f} px/frame",
        "Avg direction: " + (f"{stats['avg_dir']:.0f} deg" if stats["avg_dir"] is not None else "-"),
        f"FPS: {fps:.1f}",
    ]
    font, scale, line_h = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 22
    # Dark translucent box behind the text for readability. (A thick black
    # "outline" pass doesn't work: in OpenCV 5 a larger thickness renders a
    # bolder, wider font, so the outline no longer lines up with the text.)
    box_w = max(cv2.getTextSize(t, font, scale, 1)[0][0] for t in lines) + 16
    box_h = line_h * len(lines) + 10
    roi = img[:box_h, :box_w]
    roi[:] = (roi * 0.45).astype(img.dtype)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, line_h * (i + 1)), font, scale, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser(description="Optical flow motion tracking")
    ap.add_argument("--video", default=None, help="video path (default: webcam 0)")
    ap.add_argument("--mode", choices=["lk", "dense"], default="lk")
    ap.add_argument("--output", default=None, help="optional output video path (.mp4)")
    ap.add_argument("--width", type=int, default=640, help="resize width for speed")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else 0)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {'video ' + args.video if args.video else 'webcam'}")

    def read_frame():
        ok, f = cap.read()
        if not ok:
            return None
        h, w = f.shape[:2]
        if w > args.width:
            f = cv2.resize(f, (args.width, int(h * args.width / w)))
        return f

    # Webcams (especially on macOS) can return empty frames while warming up,
    # so retry for a few seconds before giving up.
    frame = read_frame()
    retries = 0 if args.video else 30
    while frame is None and retries > 0:
        time.sleep(0.1)  # cv2.waitKey doesn't wait when no window is open
        frame = read_frame()
        retries -= 1
    if frame is None:
        hint = "" if args.video else (
            " (on macOS, check that your terminal has camera access in "
            "System Settings > Privacy & Security > Camera)")
        raise SystemExit("Could not read the first frame" + hint)

    tracker = LucasKanadeTracker(frame) if args.mode == "lk" else DenseFlowTracker(frame)

    writer = None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    paused = False
    tick = cv2.getTickCount()

    while True:
        if not paused:
            frame = read_frame()
            if frame is None:
                break
            vis, stats = tracker.process(frame)

            now = cv2.getTickCount()
            fps = cv2.getTickFrequency() / max(now - tick, 1)
            tick = now
            draw_hud(vis, stats, args.mode, fps)

            if args.output:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                             src_fps, (w, h))
                writer.write(vis)

            cv2.imshow("Optical Flow Motion Tracking", vis)

        key = cv2.waitKey(1 if not paused else 50) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            tracker.reset()
        elif key == ord(" "):
            paused = not paused

    cap.release()
    if writer:
        writer.release()
        print(f"Saved output to {args.output}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
