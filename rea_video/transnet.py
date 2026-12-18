"""Optional cut detector: TransNetV2 (soCzech/TransNetV2, MIT) in a second Python environment.

TransNetV2 needs TensorFlow, which rea-video's own environment does not have (Python 3.14). So the network runs in a worker
(`transnet_worker.py`) started with the Python of a second environment. Configure with environment variables:

  REA_VIDEO_TRANSNET_PY    python.exe of the environment that has TensorFlow (CPU is enough)
  REA_VIDEO_TRANSNET_HOME  folder with the original `transnetv2.py` and a `weights/` folder (saved_model.pb + variables/)

Use: `rea-video decompose <video> --cut-detector transnetv2`. The default stays the built-in detector.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .util import LOG

# Probability above which a frame counts as a transition. The network's own default is 0.5, which missed 5 of 6 cuts in
# graphic and render footage (peaks 0.06-0.47); 0.05 found all of them, with no false cut on a real-footage clip.
THRESHOLD = 0.05


def available() -> str | None:
    """None when the worker can run, else the reason it cannot."""
    py, home = os.environ.get("REA_VIDEO_TRANSNET_PY"), os.environ.get("REA_VIDEO_TRANSNET_HOME")
    if not py or not Path(py).is_file():
        return "REA_VIDEO_TRANSNET_PY does not point to a python.exe"
    if not home or not (Path(home) / "transnetv2.py").is_file() or not (Path(home) / "weights" / "saved_model.pb").is_file():
        return "REA_VIDEO_TRANSNET_HOME needs transnetv2.py and weights/saved_model.pb"
    return None


def detect_cuts(video: str | Path, n_frames: int, fps: float, threshold: float = THRESHOLD, min_shot_s: float = 0.35) -> list[dict]:
    """Cuts as the survey format `shots_from_cuts` takes ({"frame", "kind", "p"}).
    Raises RuntimeError when the worker cannot run or its frame count differs from the video track: a run that asked for
    TransNetV2 must not silently end up with the built-in detector's cuts."""
    why = available()
    if why:
        raise RuntimeError(f"TransNetV2 not available: {why}")
    home = Path(os.environ["REA_VIDEO_TRANSNET_HOME"])
    # -I: no script folder and no PYTHONPATH on sys.path (this folder's packaging.py would shadow the `packaging` TensorFlow imports)
    cmd = [os.environ["REA_VIDEO_TRANSNET_PY"], "-I", str(Path(__file__).with_name("transnet_worker.py")), str(video),
           "--home", str(home), "--weights", str(home / "weights"), "--threshold", str(threshold)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"})
    if res.returncode:
        raise RuntimeError(f"TransNetV2 worker failed ({res.returncode}): {res.stderr[-400:]}")
    out = json.loads(res.stdout)
    if out["frames"] != n_frames:
        raise RuntimeError(f"TransNetV2 saw {out['frames']} frames, the video track has {n_frames}")
    # the built-in detector's minimum shot length (0.35 s): drops the first-frame artefact at 0.1 s and double hits on one dissolve
    gap = max(2, round(min_shot_s * fps))
    cuts: list[dict] = []
    for c in sorted(out["cuts"], key=lambda c: c["frame"]):
        if c["frame"] < gap or c["frame"] > n_frames - 2:
            continue
        if cuts and c["frame"] - cuts[-1]["frame"] < gap:
            if c["p"] > cuts[-1]["p"]:
                cuts[-1] = {"frame": c["frame"], "kind": "cut", "p": c["p"]}
            continue
        cuts.append({"frame": c["frame"], "kind": "cut", "p": c["p"]})
    LOG.info("TransNetV2: %d cuts at threshold %.2f", len(cuts), threshold)
    return cuts
