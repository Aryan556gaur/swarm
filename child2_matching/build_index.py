from __future__ import annotations

import argparse
from pathlib import Path

from child2_matching.encoder import DINOv2Matcher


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DINOv2 FAISS index and benchmark Child 2.")
    parser.add_argument("--catalog-dir", type=Path, default=Path("data/catalog"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--unknown-dir", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    matcher = DINOv2Matcher(index_dir=args.index_dir, similarity_threshold=args.threshold)
    count = matcher.build_index_from_dir(args.catalog_dir, args.index_dir)
    print(f"Built index with {count} embeddings (faiss={matcher.use_faiss})")

    sample_img = next(args.catalog_dir.rglob("*.jpg"), None) or next(args.catalog_dir.rglob("*.png"), None)
    if sample_img:
        bench = matcher.benchmark_crop(sample_img, runs=50, warmup=5)
        print(f"Benchmark (50 runs, 5 warmup): {bench}")

    if args.val_dir and args.val_dir.exists():
        metrics = evaluate_validation(matcher, args.val_dir, args.unknown_dir)
        print(f"Validation metrics: {metrics}")


if __name__ == "__main__":
    main()
