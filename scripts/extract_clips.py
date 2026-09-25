"""Convert a folder of videos into fixed-length uint8 .npy clips for NpyClipFolder.

    pip install av
    python scripts/extract_clips.py --src UCF101/ --dst clips/ --frames 32 --size 64

Not exercised in CI (no dataset is bundled with the repo).
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    import av  # imported lazily so the rest of the repo does not depend on it

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=64)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    for f in sorted(p for p in src.rglob("*") if p.suffix.lower() in {".avi", ".mp4", ".webm", ".mkv"}):
        with av.open(str(f)) as c:
            frames = [fr.to_ndarray(format="rgb24", width=a.size, height=a.size) for fr in c.decode(video=0)]
        if len(frames) < a.frames:
            continue
        idx = np.linspace(0, len(frames) - 1, a.frames).round().astype(int)
        out = dst / f.relative_to(src).with_suffix(".npy")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, np.stack([frames[i] for i in idx]).astype(np.uint8))


if __name__ == "__main__":
    main()
