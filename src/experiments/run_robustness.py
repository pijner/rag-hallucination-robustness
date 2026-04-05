"""Run robustness experiments under retrieval corruption."""

import random
from typing import Any

import numpy as np
from tqdm import tqdm

from src.data.loader import load_fever
from src.data.preprocessing import load_corpus_from_disk, load_refutes_pool
from src.retrieval.dense import DenseRetriever
from src.corruption.strategies import (
    contradictory_distractor,
    distractor_injection,
    evidence_dropout,
    position_perturbation,
)
from src.detectors.nli import NLICrossEncoder
from src.evaluation.metrics import (
    brier_score,
    compute_detection_metrics,
    expected_calibration_error,
)

# Module-level cache so DenseRetriever is only built once per process
_CORPUS_CACHE: dict[str, Any] = {}
# Module-level HalluciNot detector cache (loading it repeatedly causes GPU OOM)
_HDM_CACHE: Any = None


def _get_retriever(
    corpus_dir: str, retriever_type: str = "dense"
) -> tuple[DenseRetriever, list[str], list[str]]:
    """Load and cache retriever + distractor/refutes pools."""
    cache_key = f"{corpus_dir}:{retriever_type}"
    if cache_key in _CORPUS_CACHE:
        c = _CORPUS_CACHE[cache_key]
        return c["retriever"], c["distractor_pool"], c["refutes_pool"]

    passages, _ = load_corpus_from_disk(corpus_dir, distractor_only=False)
    distractor_passages, _ = load_corpus_from_disk(corpus_dir, distractor_only=True)
    refutes_passages = load_refutes_pool(corpus_dir)

    print(f"Loading dense FAISS retriever from {corpus_dir} (one-time, cached)...")
    retriever = DenseRetriever.load(passages, corpus_dir)

    _CORPUS_CACHE[cache_key] = {
        "retriever": retriever,
        "distractor_pool": distractor_passages,
        "refutes_pool": refutes_passages,
    }
    print(f"Dense index ready: {len(passages)} passages")
    return retriever, distractor_passages, refutes_passages


def _get_wiki_lookup(corpus_dir: str) -> dict[str, dict[int, str]]:
    """Build and cache a {page_id: {sent_id: text}} lookup from corpus files."""
    cache_key = f"{corpus_dir}:wiki_lookup"
    if cache_key in _CORPUS_CACHE:
        return _CORPUS_CACHE[cache_key]

    print(f"Building wiki lookup from {corpus_dir} passage index...")
    passages, passage_ids = load_corpus_from_disk(corpus_dir, distractor_only=False)
    lookup: dict[str, dict[int, str]] = {}
    for text, pid in zip(passages, passage_ids):
        parts = pid.split("__", 1)
        if len(parts) != 2:
            continue
        page_id, sent_id_str = parts
        try:
            lookup.setdefault(page_id, {})[int(sent_id_str)] = text
        except ValueError:
            continue

    _CORPUS_CACHE[cache_key] = lookup
    print(f"Wiki lookup built: {len(lookup)} pages")
    return lookup


def _apply_corruption(
    retrieved: list[str],
    strategy: str,
    level: float,
    distractor_pool: list[str],
    refutes_pool: list[str],
    rng: np.random.Generator,
) -> list[str]:
    """Dispatch to the correct corruption function."""
    if strategy == "distractor_injection":
        n_sample = min(len(retrieved), len(distractor_pool))
        sampled = rng.choice(distractor_pool, size=n_sample, replace=False).tolist()
        return distractor_injection(retrieved, sampled, ratio=level)

    elif strategy == "evidence_dropout":
        return evidence_dropout(retrieved, dropout_rate=level)

    elif strategy == "contradictory_distractor":
        count = int(round(level * 3))  # 0.0→0, 0.25→1, 0.5→2, 0.75→2, 1.0→3
        n_sample = min(count, len(refutes_pool))
        sampled = rng.choice(refutes_pool, size=n_sample, replace=False).tolist()
        return contradictory_distractor(retrieved, sampled, count=count)

    elif strategy == "position_perturbation":
        return position_perturbation(retrieved, shuffle=level > 0)

    else:
        raise ValueError(f"Unknown corruption strategy: {strategy!r}")


def run_robustness_experiment(
    detector: str = "nli",
    corruption: str = "distractor_injection",
    corruption_level: float = 0.5,
    split: str = "labelled_dev",
    limit: int | None = None,
    nli_model_path: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    corpus_dir: str = "data/corpus",
    k_retrieve: int = 5,
    seed: int = 42,
    nli_batch_size: int = 32,
    use_gold_evidence: bool = True,
    retriever_type: str = "dense",
) -> dict:
    """Run a single robustness experiment.

    Args:
        detector: "nli" or "hallucinot".
        corruption: Corruption strategy name.
        corruption_level: Severity (ratio / dropout_rate / fractional count).
        split: FEVER split to evaluate on.
        limit: Max samples (None = all SUPPORTS+REFUTES in split).
        nli_model_path: Path to fine-tuned NLI model checkpoint.
        corpus_dir: Directory with pre-built corpus files.
        k_retrieve: Number of passages to retrieve per claim.
        seed: Random seed for reproducibility.
        retriever_type: "dense" (used when use_gold_evidence=False).

    Returns:
        Dict with keys: detector, corruption, corruption_level, n_samples,
        accuracy, f1, auroc, auprc, ece, brier.
    """
    # Seed both random sources used by corruption strategies
    random.seed(seed)
    rng = np.random.default_rng(seed)

    # --- Load data ---
    # Flat dataset has one row per evidence item; keep only rows with valid gold evidence,
    # deduplicated by (claim_id, evidence_wiki_url, evidence_sentence_id).
    dataset = load_fever(split)
    seen_keys: set = set()
    samples = []
    for s in dataset:
        if s.get("label") not in ("SUPPORTS", "REFUTES"):
            continue
        if use_gold_evidence and s.get("evidence_sentence_id", -1) < 0:
            continue
        key = (
            s["id"],
            s.get("evidence_wiki_url", ""),
            s.get("evidence_sentence_id", -1),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            samples.append(s)
    if limit is not None:
        samples = samples[:limit]

    # --- Load retriever and distractor pools ---
    retriever, distractor_pool, refutes_pool = _get_retriever(
        corpus_dir, retriever_type
    )
    wiki_lookup = _get_wiki_lookup(corpus_dir) if use_gold_evidence else None

    # --- Load detector ---
    global _HDM_CACHE
    if detector == "nli":
        nli = NLICrossEncoder(model_name=nli_model_path)
        hdm = None
    elif detector == "hallucinot":
        from src.detectors.hallucinot import (
            detect_hallucination,
            get_hallucinot_detector,
        )

        if _HDM_CACHE is None:
            _HDM_CACHE = get_hallucinot_detector()
        hdm = _HDM_CACHE
        nli = None
    else:
        raise ValueError(f"Unknown detector: {detector!r}")

    # --- Phase 1: retrieve + corrupt (CPU) ---
    y_true: list[int] = []
    prepared: list[tuple[str, str]] = []  # (claim, joined_context) for NLI batch
    hdm_inputs: list[tuple[str, str]] = []  # (prompt, context_str) for HalluciNot

    desc = f"{detector} | {corruption} | level={corruption_level}"
    for sample in tqdm(samples, desc=f"{desc} [retrieve]", leave=False):
        claim: str = sample["claim"]
        y_true.append(1 if sample["label"] == "REFUTES" else 0)

        if use_gold_evidence:
            wiki_url = sample.get("evidence_wiki_url", "")
            sent_id = sample.get("evidence_sentence_id", -1)
            page_sents = (wiki_lookup.get(wiki_url) or {}) if wiki_url else {}
            gold_text = page_sents.get(sent_id, "")
            if not gold_text:
                y_true.pop()  # skip samples whose gold evidence isn't in the corpus
                continue
            # Build context: gold sentence + up to (k_retrieve-1) adjacent sentences
            all_ids = sorted(page_sents.keys())
            try:
                gold_pos = all_ids.index(sent_id)
            except ValueError:
                gold_pos = 0
            start = max(0, gold_pos - k_retrieve // 2)
            window = all_ids[start : start + k_retrieve]
            # Ensure gold sentence is always first
            retrieved = [gold_text] + [page_sents[i] for i in window if i != sent_id]
            retrieved = retrieved[:k_retrieve]
        else:
            retrieved = [p for p, _ in retriever.retrieve(claim, k=k_retrieve)]

        corrupted = _apply_corruption(
            retrieved,
            corruption,
            corruption_level,
            distractor_pool,
            refutes_pool,
            rng,
        )
        if not corrupted:
            corrupted = retrieved

        if detector == "nli":
            prepared.append((claim, " ".join(corrupted)))
        else:
            prompt = f"Is the following claim supported by the context? Claim: {claim}"
            hdm_inputs.append((prompt, " ".join(corrupted)))

    # --- Phase 2: inference (GPU for NLI, sequential for HalluciNot) ---
    y_pred: list[int] = []
    y_prob: list[float] = []

    if detector == "nli":
        all_probs = nli.predict_batch(prepared, batch_size=nli_batch_size)
        for probs in tqdm(all_probs, desc=f"{desc} [infer]", leave=False):
            hallucination_prob = float(probs[2])
            if not (0.0 <= hallucination_prob <= 1.0):
                hallucination_prob = 0.5
            y_pred.append(int(probs.argmax().item() == 2))
            y_prob.append(hallucination_prob)

    elif detector == "hallucinot":
        for prompt, context_str in tqdm(
            hdm_inputs, desc=f"{desc} [infer]", leave=False
        ):
            claim = prompt.split("Claim: ", 1)[-1]
            result = detect_hallucination(hdm, prompt, context_str, claim)
            severity = float(result.get("adjusted_hallucination_severity", 0.0))
            y_pred.append(int(severity > 0.5))
            y_prob.append(severity)

    # --- Compute metrics ---
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_prob_arr = np.array(y_prob)

    metrics = compute_detection_metrics(y_true_arr, y_pred_arr, y_prob_arr)
    metrics["ece"] = expected_calibration_error(y_true_arr, y_prob_arr)
    metrics["brier"] = brier_score(y_true_arr, y_prob_arr)
    metrics["detector"] = detector
    metrics["corruption"] = corruption
    metrics["corruption_level"] = corruption_level
    metrics["n_samples"] = len(y_true)
    metrics["retriever"] = "gold" if use_gold_evidence else retriever_type

    return metrics
