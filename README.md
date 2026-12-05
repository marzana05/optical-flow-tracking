# Optical Flow for Motion Tracking

Motion tracking with OpenCV using **Lucas-Kanade** sparse optical flow: it finds Shi-Tomasi corner points, follows them between consecutive frames, and draws fading tracking lines and arrows. The arrow shows the direction of movement; its length and colour show the magnitude (green = slow, red = fast).

Note: it only follows corner-like points, so smooth round objects with no corners (e.g. a plain circle) are not tracked.

## Requirements

```
pip install opencv-python numpy
```

## Usage

```
python optical_flow_tracking.py                        # webcam
python optical_flow_tracking.py --video input.mp4      # video file
python optical_flow_tracking.py --video in.mp4 --output out.mp4
```

Keys: `q` / `Esc` quit, `r` reset tracked points, `space` pause.

## Results

On a test video with a square moving right (4 px/frame) and a circle moving down (3 px/frame):

4 points tracked (the square's corners), average speed 3.96 px/frame, direction 0 deg (right), about 33 FPS. The plain circle has no corners, so it is not tracked.

![Lucas-Kanade output](results/lucas_kanade.png)
