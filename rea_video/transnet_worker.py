"""Cut detection with TransNetV2 (soCzech/TransNetV2, MIT), run in its own virtualenv.

rea-video itself runs on a Python without TensorFlow. This script runs in a second environment (TensorFlow CPU, Python <= 3.12)
and is called by `rea_video.transnet.detect_cuts` as a subprocess. It prints one JSON object on stdout:

  {"frames": N, "fps": f, "scenes": [[first, last], ...], "cuts": [{"frame": first_frame_after_the_peak, "p": peak_probability}]}

Usage: python -I transnet_worker.py <video> --home <dir with transnetv2.py> --weights <dir with saved_model.pb> [--threshold 0.5]
Frames are decoded one by one (no frame-rate conversion), so the frame numbers match the frame numbers of the video track.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

W, H = 48, 27  # input size of the network


def decode(video: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-an", "-fps_mode", "passthrough", "-vf", f"scale={W}:{H}:flags=area",
                          "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def fps_of(video: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                          "-of", "csv=p=0", video], capture_output=True, text=True, check=True).stdout.strip()
    a, b = out.split("/")
    return float(a) / float(b)


def scenes_from(pred: np.ndarray, threshold: float) -> list[list[int]]:
    """Same rule as `predictions_to_scenes` in the original repo: frames above the threshold are transition frames."""
    p = (pred > threshold).astype(np.uint8)
    scenes, start, prev, t = [], 0, 0, 0
    for i, t in enumerate(p):
        if prev == 1 and t == 0:
            start = i
        if prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        prev = t
    if t == 0:
        scenes.append([start, len(p) - 1])
    return scenes or [[0, len(p) - 1]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--home", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    sys.path.insert(0, a.home)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from transnetv2 import TransNetV2  # original code, MIT

    frames = decode(a.video)
    model = TransNetV2(a.weights)
    stdout, sys.stdout = sys.stdout, sys.stderr  # the original code prints progress; keep stdout clean for the JSON
    try:
        single, _ = model.predict_frames(frames)
    finally:
        sys.stdout = stdout
    scenes = scenes_from(single, a.threshold)
    # one cut per run of frames above the threshold, at the frame after the run's peak: a hard cut is one or two frames, so this is
    # the first frame of the new shot; a dissolve is a plateau, and the peak is its middle (the end of the plateau came 0.3 s late)
    cuts, i, over = [], 0, single > a.threshold
    while i < len(over):
        if over[i]:
            j = i
            while j + 1 < len(over) and over[j + 1]:
                j += 1
            k = i + int(np.argmax(single[i:j + 1]))
            if k + 1 < len(single):
                cuts.append({"frame": k + 1, "p": round(float(single[k]), 3)})
            i = j + 1
        else:
            i += 1
    print(json.dumps({"frames": int(len(frames)), "fps": round(fps_of(a.video), 3), "scenes": scenes, "cuts": cuts}))


if __name__ == "__main__":
    main()
