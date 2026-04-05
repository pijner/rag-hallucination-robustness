"""Build filtered FAISS corpus and NLI training dataset from FEVER + wiki_pages.

Usage:
    uv run python scripts/build_corpus.py --out_dir data/corpus

This script:
1. Collects all Wikipedia page IDs cited in FEVER evidence annotations.
2. Loads those pages + a random sample of distractor pages from wiki_pages.
3. Parses pages into sentence-level passages and saves to disk.
4. Builds NLI training data (claim + gold evidence sentence + label) and saves as JSONL.
5. Builds a pool of REFUTES evidence sentences for contradictory distractor experiments.

Expected output files in --out_dir:
    passages.json              — all sentence strings (cited + distractor pages)
    passage_ids.json           — "{page_id}__{sent_id}" identifiers
    distractor_passages.json   — sentences from non-cited distractor pages only
    refutes_evidence_pool.json — gold evidence from REFUTES training samples
    nli_train.jsonl            — NLI training examples {claim, evidence, label}
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root: uv run python scripts/build_corpus.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocessing import (
    extract_cited_page_ids,
    build_wiki_lookup,
    build_filtered_corpus,
    build_nli_dataset,
    build_refutes_evidence_pool,
    save_corpus,
    save_nli_dataset,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build filtered FAISS corpus and NLI dataset")
    p.add_argument(
        "--out_dir",
        default="data/corpus",
        help="Output directory for corpus files (default: data/corpus)",
    )
    p.add_argument(
        "--n_distractor_pages",
        type=int,
        default=20_000,
        help="Number of non-cited wiki pages to include as distractors (default: 20000)",
    )
    p.add_argument(
        "--max_nli_per_class",
        type=int,
        default=20_000,
        help="Max NLI samples per class for balance (default: 20000)",
    )
    p.add_argument(
        "--fever_splits",
        nargs="+",
        default=["train", "labelled_dev"],
        help="FEVER splits to scan for cited page IDs (default: train labelled_dev)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for distractor sampling (default: 42)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("Step 1: Extracting cited page IDs from FEVER evidence")
    print("=" * 60)
    cited_ids = extract_cited_page_ids(args.fever_splits)

    print("\n" + "=" * 60)
    print("Step 2: Building wiki lookup (cited + distractor pages)")
    print("=" * 60)
    wiki_lookup, distractor_page_ids = build_wiki_lookup(
        cited_ids,
        n_distractor_pages=args.n_distractor_pages,
        seed=args.seed,
    )
    print(f"Wiki lookup: {len(wiki_lookup)} pages loaded")

    print("\n" + "=" * 60)
    print("Step 3: Building flat passage corpus")
    print("=" * 60)
    passages, passage_ids, distractor_passages = build_filtered_corpus(
        wiki_lookup, cited_ids, distractor_page_ids
    )
    print(f"Total passages: {len(passages)}")
    print(f"Distractor passages: {len(distractor_passages)}")

    print("\n" + "=" * 60)
    print("Step 4: Building NLI training dataset")
    print("=" * 60)
    nli_records = build_nli_dataset(
        wiki_lookup,
        split="train",
        max_per_class=args.max_nli_per_class,
    )

    print("\n" + "=" * 60)
    print("Step 5: Building refutes evidence pool")
    print("=" * 60)
    refutes_pool = build_refutes_evidence_pool(wiki_lookup, split="train")

    print("\n" + "=" * 60)
    print("Step 6: Saving to disk")
    print("=" * 60)
    save_corpus(passages, passage_ids, distractor_passages, refutes_pool, args.out_dir)
    save_nli_dataset(nli_records, str(Path(args.out_dir) / "nli_train.jsonl"))

    print("\nDone! Verify outputs:")
    print(f"  ls -lh {args.out_dir}/")


if __name__ == "__main__":
    main()
