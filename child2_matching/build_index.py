from __future__ import annotations

import argparse
import re
from pathlib import Path

from child2_matching.encoder import DINOv2Matcher
from orchestrator.rules import SwarmRules


def evaluate_validation(
    matcher: DINOv2Matcher,
    val_dir: Path,
    unknown_dir: Path | None = None,
) -> dict[str, float]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    known_total = 0
    known_top1 = 0
    known_sims: list[float] = []
    impostor_sims: list[float] = []

    for item_dir in sorted(val_dir.iterdir()):
        if not item_dir.is_dir():
            continue
        expected = item_dir.name
        for p in sorted(item_dir.iterdir()):
            if p.suffix.lower() not in exts:
                continue
            vec = matcher.embed_path(p)
            pred, sim = matcher.match_embedding(vec)
            known_total += 1
            if pred == expected:
                known_top1 += 1
                known_sims.append(sim)
            else:
                impostor_sims.append(sim)

    unk_total = 0
    unk_rejected = 0
    unk_sims: list[float] = []
    if unknown_dir and unknown_dir.exists():
        for p in sorted(unknown_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                vec = matcher.embed_path(p)
                pred, sim = matcher.match_embedding(vec)
                unk_total += 1
                unk_sims.append(sim)
                if pred == "unknown":
                    unk_rejected += 1

    return {
        "known_total": float(known_total),
        "top1_accuracy": (known_top1 / known_total) if known_total else 0.0,
        "unknown_total": float(unk_total),
        "unknown_rejection_rate": (unk_rejected / unk_total) if unk_total else 0.0,
        "min_known_sim": min(known_sims) if known_sims else 0.0,
        "max_unknown_sim": max(unk_sims) if unk_sims else 0.0,
        "max_impostor_sim": max(impostor_sims) if impostor_sims else 0.0,
    }


def calibrate_threshold(
    matcher: DINOv2Matcher,
    val_dir: Path,
    unknown_dir: Path,
) -> float:
    """Pick the smallest cosine threshold where unknown false-matches drop to 0 (<1%)."""
    old_thresh = matcher.similarity_threshold
    matcher.similarity_threshold = -1.0
    stats = evaluate_validation(matcher, val_dir, unknown_dir)
    matcher.similarity_threshold = old_thresh
    # Set just above max unknown similarity (clamped inside [0.45, 0.99])
    margin = 0.02
    cand = stats["max_unknown_sim"] + margin
    return round(max(0.45, min(0.99, cand)), 4)


def update_rules_threshold(rules_path: Path, threshold: float) -> None:
    """Update c2_similarity_threshold in rules.yaml while preserving comments and layout."""
    text = rules_path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"^(c2_similarity_threshold:\s*)([0-9.]+)",
        rf"\g<1>{threshold:.4f}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f"Could not find c2_similarity_threshold in {rules_path}")
    rules_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DINOv2 index and benchmark Child 2.")
    parser.add_argument("--catalog-dir", type=Path, default=Path("data/catalog"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--unknown-dir", type=Path, default=None)
    parser.add_argument("--rules", type=Path, default=Path("orchestrator/rules.yaml"))
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override threshold; defaults to c2_similarity_threshold in --rules.",
    )
    parser.add_argument("--calibrate", action="store_true", help="Calibrate threshold on val+unknown.")
    parser.add_argument("--write-rules", action="store_true", help="Write calibrated threshold to --rules.")
    args = parser.parse_args()

    rules = SwarmRules.load(args.rules)
    thresh = args.threshold if args.threshold is not None else rules.c2_similarity_threshold

    matcher = DINOv2Matcher(index_dir=args.index_dir, similarity_threshold=thresh)
    count = matcher.build_index_from_dir(args.catalog_dir, args.index_dir)
    print(f"Built index with {count} embeddings (faiss={matcher.use_faiss}, threshold={thresh})")

    sample_img = next(args.catalog_dir.rglob("*.jpg"), None) or next(args.catalog_dir.rglob("*.png"), None)
    if sample_img:
        bench = matcher.benchmark_crop(sample_img, runs=50, warmup=5)
        print(f"Benchmark (50 runs, 5 warmup): {bench}")

    if args.val_dir and args.val_dir.exists():
        if args.calibrate and args.unknown_dir and args.unknown_dir.exists():
            calibrated = calibrate_threshold(matcher, args.val_dir, args.unknown_dir)
            matcher.similarity_threshold = calibrated
            print(f"Calibrated threshold: {calibrated}")
            if args.write_rules:
                update_rules_threshold(args.rules, calibrated)
                print(f"Updated {args.rules} c2_similarity_threshold={calibrated}")
        metrics = evaluate_validation(matcher, args.val_dir, args.unknown_dir)
        print(f"Validation metrics: {metrics}")


if __name__ == "__main__":
    main()
