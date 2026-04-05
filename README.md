# Hallucination Detection Under Retrieval Corruption

ECE657D Research Project — Evaluating robustness and calibration of hallucination detectors when retrieval quality degrades in RAG pipelines.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Ubuntu/Debian, install the `liblzma` system library first (required by the HuggingFace `datasets` package):

```bash
sudo apt-get install liblzma-dev xz-utils
```

Then install Python and project dependencies (Python 3.12 required — 3.13+ breaks PyTorch):

```bash
cd project
uv python install 3.12.3
uv python pin 3.12.3
uv sync
```

## Project Structure

```
project/
├── src/
│   ├── data/        # FEVER loading, corpus preprocessing
│   ├── retrieval/   # Dense FAISS retriever
│   ├── corruption/  # Four retrieval corruption strategies
│   ├── detectors/   # NLI cross-encoder, HalluciNot
│   ├── evaluation/  # Metrics (accuracy, F1, AUROC, AUPRC, ECE, Brier)
│   └── experiments/ # Robustness experiment runner
├── scripts/
│   ├── build_corpus.py        # Build passage corpus from FEVER + wiki_pages
│   ├── build_dense_index.py   # Build FAISS index from corpus
│   └── run_experiments.py     # Sweep runner
├── data/corpus/               # Generated corpus + FAISS index
├── results/                   # Experiment outputs (all 80 conditions)
└── streamlit_app.py           # Interactive results dashboard
```

## Reproducing Results

### 1. Build the corpus

Downloads FEVER and Wikipedia from HuggingFace (~4 GB), builds the passage corpus and distractor pools:

```bash
uv run python scripts/build_corpus.py --out_dir data/corpus
```

### 2. Build the dense index

Encodes 221,977 passages with `multi-qa-MiniLM-L6-cos-v1` and saves a FAISS flat index:

```bash
uv run python scripts/build_dense_index.py --corpus_dir data/corpus
```

### 3. Run experiments

**NLI — gold evidence:**
```bash
uv run python scripts/run_experiments.py --detectors nli --retriever gold --output_dir results/nli_gold/
```

**NLI — dense retrieval:**
```bash
uv run python scripts/run_experiments.py --detectors nli --retriever dense --output_dir results/nli_dense/
```

**HalluciNot — gold evidence:**
```bash
uv run python scripts/run_experiments.py --detectors hallucinot --retriever gold --output_dir results/hallucinot_gold/
```

**HalluciNot — dense retrieval:**
```bash
uv run python scripts/run_experiments.py --detectors hallucinot --retriever dense --output_dir results/hallucinot_dense/
```

All results are already in `results/`. Smoke test with `--limit 50` to verify the pipeline before a full run.

### 4. Visualize

```bash
uv run streamlit run streamlit_app.py
```
