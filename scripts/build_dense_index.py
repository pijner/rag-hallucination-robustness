"""Build and save a dense FAISS index from the pre-built FAISS corpus.

Usage:
    uv run python scripts/build_dense_index.py
    uv run python scripts/build_dense_index.py --corpus_dir data/corpus --model sentence-transformers/multi-qa-MiniLM-L6-cos-v1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocessing import load_corpus_from_disk
from src.retrieval.dense import DenseRetriever


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build dense FAISS retrieval index")
    p.add_argument(
        "--corpus_dir",
        default="data/corpus",
        help="Directory with pre-built corpus files (passages.json, passage_ids.json)",
    )
    p.add_argument(
        "--model",
        default=DenseRetriever.DEFAULT_MODEL,
        help=f"Sentence-transformer model to encode passages (default: {DenseRetriever.DEFAULT_MODEL})",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Encoding batch size (default: 256)",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Device: 'cuda' or 'cpu' (auto-detected if omitted)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    corpus_dir = Path(args.corpus_dir)

    if not corpus_dir.exists():
        print(f"ERROR: corpus_dir '{corpus_dir}' not found. Run scripts/build_corpus.py first.")
        sys.exit(1)

    index_path = corpus_dir / "faiss.index"
    if index_path.exists():
        print(f"FAISS index already exists at {index_path}. Delete it to rebuild.")
        sys.exit(0)

    print(f"Loading passages from {corpus_dir}...")
    passages, passage_ids = load_corpus_from_disk(str(corpus_dir), distractor_only=False)
    print(f"Loaded {len(passages)} passages")

    print(f"Building dense index with model: {args.model}")
    DenseRetriever.build_and_save(
        passages=passages,
        out_dir=str(corpus_dir),
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
    )

    print(f"\nDone. Index saved to {corpus_dir}/faiss.index")
    print(f"Model name saved to {corpus_dir}/dense_model_name.txt")
    print("\nNext: run experiments with dense retrieval:")
    print("  uv run python scripts/run_experiments.py --retriever dense --no_gold_evidence")


if __name__ == "__main__":
    main()
