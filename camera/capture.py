from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def capture_photos(out_dir: Path, count: int, prefix: str = "img", source: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source {source}")
    print(f"Capturing {count} photos to {out_dir}. Press SPACE to capture, Q to quit.")
    saved = 0
    try:
        while saved < count:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            preview = frame.copy()
            cv2.putText(
                preview,
                f"{prefix}: {saved}/{count} (SPACE=snap, Q=quit)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Swarm Capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                p = out_dir / f"{prefix}_{saved:03d}.jpg"
                cv2.imwrite(str(p), frame)
                print(f"Saved {p}")
                saved += 1
            elif key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture catalog or validation photos from webcam.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--prefix", type=str, default="img")
    parser.add_argument("--source", type=int, default=0)
    args = parser.parse_args()
    capture_photos(args.out, args.count, args.prefix, args.source)
