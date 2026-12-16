from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2

CATALOG_ITEMS = [
    ("mug-blue-01", "log"),
    ("bottle-steel-02", "log"),
    ("charger-usbc-03", "log"),
    ("notebook-spiral-04", "log"),
    ("alert-item-99", "alert"),
]


def _snap_loop(
    cap: cv2.VideoCapture,
    out_dir: Path,
    count: int,
    prefix: str,
    prompt: str,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    while len(saved) < count:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.03)
            continue
        vis = frame.copy()
        cv2.putText(
            vis,
            f"{prompt} [{len(saved)}/{count}]",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            vis,
            "SPACE = snap | S = skip stage | Q = quit",
            (16, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        cv2.imshow("Model Swarm Capture", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            p = out_dir / f"{prefix}_{len(saved):03d}.jpg"
            cv2.imwrite(str(p), frame)
            saved.append(p)
            print(f"Saved {p}")
        elif key in (ord("s"), ord("S")):
            print(f"Skipped remaining in {prefix}")
            break
        elif key in (ord("q"), 27):
            raise KeyboardInterrupt("User quit capture")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Guided webcam collector for real catalog, val, and golden set.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/real"))
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--catalog-count", type=int, default=15)
    parser.add_argument("--val-count", type=int, default=5)
    parser.add_argument("--golden-per-class", type=int, default=4)
    parser.add_argument(
        "--stage",
        choices=["catalog", "val", "golden", "all"],
        default="all",
        help="Run a single session (e.g. catalog now, val later in different lighting).",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam {args.source}")

    try:
        if args.stage in ("catalog", "all"):
            for cid, _ in CATALOG_ITEMS:
                _snap_loop(
                    cap,
                    args.out_dir / "catalog" / cid,
                    args.catalog_count,
                    cid,
                    f"CATALOG: Hold '{cid}' (vary angles)",
                )

        if args.stage in ("val", "all"):
            for cid, _ in CATALOG_ITEMS:
                _snap_loop(
                    cap,
                    args.out_dir / "val" / cid,
                    args.val_count,
                    f"{cid}_val",
                    f"VAL: '{cid}' (new angle/lighting)",
                )
            _snap_loop(
                cap,
                args.out_dir / "unknown",
                args.val_count,
                "unk",
                "UNKNOWN: Hold 1-2 items NOT in catalog",
            )

        if args.stage in ("golden", "all"):
            manifest: list[dict[str, Any]] = []
            gdir = args.out_dir / "golden"
            idx = 0
            for cid, expected in CATALOG_ITEMS:
                paths = _snap_loop(
                    cap,
                    gdir,
                    args.golden_per_class,
                    f"g_{cid}",
                    f"GOLDEN KNOWN: '{cid}'",
                )
                for p in paths:
                    manifest.append(
                        {"frame": str(p), "kind": "known", "catalog_id": cid, "expected_action": expected, "motion": 0.5}
                    )
                    idx += 1

            for p in _snap_loop(cap, gdir, 5, "g_unknown", "GOLDEN UNKNOWN: item NOT in catalog"):
                manifest.append(
                    {"frame": str(p), "kind": "unknown", "catalog_id": "unknown", "expected_action": "escalate", "motion": 0.5}
                )
            for p in _snap_loop(cap, gdir, 3, "g_empty", "GOLDEN EMPTY: clear bench (no item)"):
                manifest.append(
                    {"frame": str(p), "kind": "empty", "catalog_id": "none", "expected_action": "ignore", "motion": 0.001}
                )
            for p in _snap_loop(cap, gdir, 2, "g_two", "GOLDEN TWO ITEMS: 2 catalog items together"):
                manifest.append(
                    {"frame": str(p), "kind": "two_items", "catalog_id": CATALOG_ITEMS[0][0], "expected_action": "log", "motion": 0.5}
                )
            for p in _snap_loop(cap, gdir, 2, "g_lowlight", "GOLDEN LOW-LIGHT: dim/shadowed item"):
                manifest.append(
                    {"frame": str(p), "kind": "low_light", "catalog_id": CATALOG_ITEMS[0][0], "expected_action": "log", "motion": 0.5}
                )

            mpath = gdir / "manifest.json"
            mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"Saved golden manifest ({len(manifest)} frames) to {mpath}")
    except KeyboardInterrupt:
        print("Capture stopped early.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
