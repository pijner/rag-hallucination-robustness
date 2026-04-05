"""Sweep robustness experiments across detectors, corruption strategies, and levels.

Usage (smoke test — 50 samples, NLI only, one strategy):
    uv run python scripts/run_experiments.py \
        --detectors nli \
        --strategies distractor_injection \
        --levels 0.0 0.5 1.0 \
        --limit 50

Usage (full sweep):
    uv run python scripts/run_experiments.py \
        --split labelled_dev \
        --output_dir results

Results are saved incrementally after each experiment run so partial results
survive crashes. Output: results/results.json (or results/results.csv).
"""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiments.run_robustness import run_robustness_experiment

CORRUPTION_STRATEGIES = [
    "distractor_injection",
    "evidence_dropout",
    "contradictory_distractor",
    "position_perturbation",
]
CORRUPTION_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
DETECTORS = ["nli", "hallucinot"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep robustness experiments")
    p.add_argument(
        "--detectors",
        nargs="+",
        default=DETECTORS,
        help=f"Detectors to evaluate (default: {DETECTORS})",
    )
    p.add_argument(
        "--strategies",
        nargs="+",
        default=CORRUPTION_STRATEGIES,
        help="Corruption strategies to test",
    )
    p.add_argument(
        "--levels",
        nargs="+",
        type=float,
        default=CORRUPTION_LEVELS,
        help=f"Corruption levels to sweep (default: {CORRUPTION_LEVELS})",
    )
    p.add_argument("--split", default="labelled_dev", help="FEVER split to evaluate on")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max samples per experiment (None = full split)",
    )
    p.add_argument("--output_dir", default="results", help="Directory to save results")
    p.add_argument(
        "--format",
        choices=["json", "csv"],
        default="json",
        help="Output format (default: json)",
    )
    p.add_argument(
        "--corpus_dir",
        default="data/corpus",
        help="Directory with pre-built corpus files (default: data/corpus)",
    )
    p.add_argument(
        "--k_retrieve",
        type=int,
        default=5,
        help="Number of passages to retrieve per claim (default: 5)",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument(
        "--nli_model",
        default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        help="NLI model path or HuggingFace ID (default: pretrained DeBERTa-v3-base-mnli-fever-anli)",
    )
    p.add_argument(
        "--nli_batch_size",
        type=int,
        default=32,
        help="NLI inference batch size (default: 32, increase if GPU has headroom)",
    )
    p.add_argument(
        "--retriever",
        choices=["dense", "gold"],
        default="gold",
        help="Retrieval mode: 'gold' = FEVER gold evidence, 'dense' = FAISS dense retrieval (default: gold)",
    )
    return p.parse_args()


def _save_results(results: list[dict], out_dir: Path, fmt: str) -> None:
    if not results:
        return
    if fmt == "json":
        with open(out_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)
    elif fmt == "csv":
        # Collect all keys in order, error keys may vary
        all_keys: list[str] = []
        seen: set[str] = set()
        for r in results:
            for k in r:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)
        with open(out_dir / "results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(args.detectors, args.strategies, args.levels))
    n = len(combos)
    use_gold = args.retriever == "gold"
    retriever_type = args.retriever if not use_gold else "dense"

    print(f"Running {n} experiment combinations")
    print(f"  Detectors:  {args.detectors}")
    print(f"  Strategies: {args.strategies}")
    print(f"  Levels:     {args.levels}")
    print(f"  Split:      {args.split} (limit={args.limit})")
    print(f"  Retriever:  {args.retriever}")
    print(f"  Output:     {out_dir}/results.{args.format}")
    print()

    all_results: list[dict] = []

    for i, (detector, strategy, level) in enumerate(combos):
        print(f"[{i + 1}/{n}] detector={detector}  strategy={strategy}  level={level}")
        try:
            result = run_robustness_experiment(
                detector=detector,
                corruption=strategy,
                corruption_level=level,
                split=args.split,
                limit=args.limit,
                nli_model_path=args.nli_model,
                corpus_dir=args.corpus_dir,
                k_retrieve=args.k_retrieve,
                seed=args.seed,
                nli_batch_size=args.nli_batch_size,
                use_gold_evidence=use_gold,
                retriever_type=retriever_type,
            )
            # Print a quick summary
            print(
                f"       accuracy={result.get('accuracy', 0):.3f}  "
                f"f1={result.get('f1', 0):.3f}  "
                f"auroc={result.get('auroc', 0):.3f}  "
                f"ece={result.get('ece', 0):.3f}"
            )
        except Exception as exc:
            import traceback
            print(f"       ERROR: {exc}")
            traceback.print_exc()
            result = {
                "detector": detector,
                "corruption": strategy,
                "corruption_level": level,
                "error": str(exc),
            }

        all_results.append(result)
        # Save incrementally so partial results are preserved on crash
        _save_results(all_results, out_dir, args.format)

    print(f"\nDone. {len(all_results)} results saved to {out_dir}/results.{args.format}")


if __name__ == "__main__":
    main()
