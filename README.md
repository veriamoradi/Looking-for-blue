# Looking for Blue

An early real-time computer vision experiment (2021) that detects blue objects in a webcam feed and traces their movement in orange. The original code uses OpenCV and NumPy.

## Method

- Convert camera frames from BGR to HSV.
- Threshold the blue color range and erode the mask.
- Detect contours and draw a trajectory.

## Run

```bash
python -m pip install opencv-python numpy
python donbal_abi.py
```

A webcam is required. Press `q` to quit. The original script also uses `c` to reset tracking and `s` to save a frame.

## Status

Legacy learning project. Lighting and camera conditions affect detection; the original implementation has not been validated on current environments.
