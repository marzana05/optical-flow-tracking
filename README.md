# Optical Flow for Motion Tracking

Motion tracking with OpenCV using two optical flow methods:

- **Lucas-Kanade (sparse):** tracks Shi-Tomasi corner points between frames and draws fading tracking lines and arrows (colour shows speed: green = slow, red = fast).
  Note: it only follows corner-like points, so smooth round objects with no corners (e.g. a plain circle) are not tracked; use dense mode for those.
- **Farneback (dense):** estimates motion for every pixel and shows a grid of motion arrows next to an HSV colour map (hue = direction, brightness = speed).

## Requirements

```
pip install opencv-python numpy
```

## Usage

```
python optical_flow_tracking.py                        # webcam, Lucas-Kanade
python optical_flow_tracking.py --video input.mp4      # video file
python optical_flow_tracking.py --mode dense           # Farneback dense flow
python optical_flow_tracking.py --video in.mp4 --output out.mp4
```

Keys: `q` / `Esc` quit, `r` reset tracked points, `space` pause.

## Results

On a test video with a square moving right (4 px/frame) and a circle moving down (3 px/frame):

**Lucas-Kanade (sparse)**: 4 points tracked (the square's corners), average speed 3.96 px/frame, direction 0 deg (right), about 33 FPS

![Lucas-Kanade output](results/lucas_kanade.png)

**Farneback (dense)**: average speed 3.00 px/frame, about 13 FPS; arrows on the left, direction colour map on the right (red = right, green = down)

![Farneback output](results/farneback_dense.png)
