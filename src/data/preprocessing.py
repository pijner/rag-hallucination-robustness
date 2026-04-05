"""Build filtered FAISS corpus and NLI training dataset from FEVER + wiki_pages.

The HuggingFace `fever/fever` dataset is flat: one row per evidence item, with
fields `evidence_wiki_url` and `evidence_sentence_id` rather than a nested
`evidence` list. Multiple rows may share the same claim `id`.
"""

import json
import random
from pathlib import Path

from src.data.loader import load_fever, load_wiki_pages


def _parse_wiki_lines(lines_str: str, text_fallback: str = "") -> dict[int, str]:
    """Parse FEVER wiki_pages `lines` field into {sentence_id: text} dict.

    The `lines` field is tab-separated: "sentence_id\\tsentence_text\\n".
    Falls back to using `text` as sentence 0 when `lines` is empty.
    """
    result = {}
    if lines_str:
        for line in lines_str.split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                try:
                    sent_id = int(parts[0])
                    result[sent_id] = parts[1].strip()
                except ValueError:
                    continue
    if not result and text_fallback:
        result[0] = text_fallback.strip()
    return result


def extract_cited_page_ids(splits: list[str] | None = None) -> set[str]:
    """Collect all evidence_wiki_url values from FEVER splits.

    The HuggingFace FEVER dataset has flat evidence fields:
    `evidence_wiki_url` and `evidence_sentence_id`.

    Args:
        splits: FEVER splits to scan. Defaults to ["train", "labelled_dev"].

    Returns:
        Set of page ID strings matching wiki_pages `id` field.
    """
    if splits is None:
        splits = ["train", "labelled_dev"]

    cited: set[str] = set()
    for split in splits:
        print(f"Extracting cited page IDs from FEVER split: {split}")
        dataset = load_fever(split)
        for sample in dataset:
            url = sample.get("evidence_wiki_url", "")
            if url:
                cited.add(url)
    print(f"Found {len(cited)} cited page IDs")
    return cited


def build_wiki_lookup(
    cited_ids: set[str],
    n_distractor_pages: int = 20_000,
    seed: int = 42,
) -> tuple[dict[str, dict[int, str]], list[str]]:
    """Load wiki_pages and build lookup + distractor list.

    Args:
        cited_ids: Set of page IDs to include as evidence pages.
        n_distractor_pages: How many non-cited pages to sample as distractors.
        seed: Random seed for distractor sampling.

    Returns:
        wiki_lookup: {page_id: {sentence_id: text}} for all loaded pages.
        distractor_page_ids: List of non-cited page IDs sampled as distractors.
    """
    rng = random.Random(seed)
    wiki_pages = load_wiki_pages()

    wiki_lookup: dict[str, dict[int, str]] = {}
    distractor_candidates: list[str] = []

    print(f"Scanning wiki_pages ({len(cited_ids)} cited pages to match)...")
    for page in wiki_pages:
        page_id = page["id"]
        if not page_id:
            continue
        sentences = _parse_wiki_lines(
            page.get("lines", "") or "",
            text_fallback=page.get("text", "") or "",
        )
        if not sentences:
            continue
        if page_id in cited_ids:
            wiki_lookup[page_id] = sentences
        else:
            distractor_candidates.append(page_id)

    print(f"Cited pages loaded into wiki_lookup: {len(wiki_lookup)}")

    # Sample distractor pages and load them
    n_sample = min(n_distractor_pages, len(distractor_candidates))
    distractor_page_ids = rng.sample(distractor_candidates, n_sample)
    distractor_set = set(distractor_page_ids)

    print(f"Loading {n_sample} distractor pages...")
    for page in wiki_pages:
        page_id = page["id"]
        if not page_id or page_id not in distractor_set or page_id in wiki_lookup:
            continue
        sentences = _parse_wiki_lines(
            page.get("lines", "") or "",
            text_fallback=page.get("text", "") or "",
        )
        if sentences:
            wiki_lookup[page_id] = sentences

    print(f"Total pages in wiki_lookup: {len(wiki_lookup)}")
    return wiki_lookup, distractor_page_ids


def build_filtered_corpus(
    wiki_lookup: dict[str, dict[int, str]],
    cited_ids: set[str],
    distractor_page_ids: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Build flat passage lists from wiki_lookup.

    Args:
        wiki_lookup: {page_id: {sentence_id: text}}
        cited_ids: Set of evidence page IDs.
        distractor_page_ids: List of non-cited page IDs for distractor pool.

    Returns:
        passages: All sentence strings (cited + distractor pages).
        passage_ids: "{page_id}__{sent_id}" identifiers.
        distractor_passages: Sentence strings from distractor pages only.
    """
    passages: list[str] = []
    passage_ids: list[str] = []
    distractor_passages: list[str] = []

    distractor_set = set(distractor_page_ids)

    for page_id, sents in wiki_lookup.items():
        for sent_id, text in sents.items():
            text = text.strip()
            if not text:
                continue
            passages.append(text)
            passage_ids.append(f"{page_id}__{sent_id}")
            if page_id in distractor_set:
                distractor_passages.append(text)

    return passages, passage_ids, distractor_passages


def build_nli_dataset(
    wiki_lookup: dict[str, dict[int, str]],
    split: str = "train",
    max_per_class: int | None = 20_000,
) -> list[dict]:
    """Build NLI training examples from FEVER gold evidence.

    The flat FEVER dataset has one row per evidence item. We use rows where
    `evidence_sentence_id >= 0` and `evidence_wiki_url` is present.

    SUPPORTS → label=0 (entailment), REFUTES → label=2 (contradiction).
    NOT ENOUGH INFO skipped.

    Args:
        wiki_lookup: {page_id: {sentence_id: text}}
        split: FEVER split to use.
        max_per_class: Cap samples per class. None = no cap.

    Returns:
        List of {"claim": str, "evidence": str, "label": int} dicts.
    """
    dataset = load_fever(split)
    label_map = {"SUPPORTS": 0, "REFUTES": 2}

    supports_records: list[dict] = []
    refutes_records: list[dict] = []
    seen: set[tuple] = set()  # deduplicate by (claim_id, wiki_url, sent_id)

    for sample in dataset:
        label_str = sample.get("label", "")
        if label_str not in label_map:
            continue

        sent_id = sample.get("evidence_sentence_id", -1)
        wiki_url = sample.get("evidence_wiki_url", "")
        claim_id = sample.get("id")

        if not wiki_url or sent_id < 0:
            continue

        dedup_key = (claim_id, wiki_url, sent_id)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        page_sents = wiki_lookup.get(wiki_url)
        if page_sents is None:
            continue
        evidence_text = page_sents.get(sent_id, "").strip()
        if not evidence_text:
            continue

        record = {
            "claim": sample["claim"],
            "evidence": evidence_text,
            "label": label_map[label_str],
        }
        if label_str == "SUPPORTS":
            supports_records.append(record)
        else:
            refutes_records.append(record)

    if max_per_class is not None:
        supports_records = supports_records[:max_per_class]
        refutes_records = refutes_records[:max_per_class]

    print(
        f"NLI dataset ({split}): {len(supports_records)} SUPPORTS, {len(refutes_records)} REFUTES"
    )
    return supports_records + refutes_records


def build_refutes_evidence_pool(
    wiki_lookup: dict[str, dict[int, str]],
    split: str = "train",
    max_samples: int = 10_000,
) -> list[str]:
    """Build pool of gold evidence sentences from REFUTES training samples.

    Used as contradictory distractors during corruption experiments.
    """
    dataset = load_fever(split)
    pool: list[str] = []
    seen: set[tuple] = set()

    for sample in dataset:
        if sample.get("label") != "REFUTES":
            continue
        sent_id = sample.get("evidence_sentence_id", -1)
        wiki_url = sample.get("evidence_wiki_url", "")
        if not wiki_url or sent_id < 0:
            continue
        key = (wiki_url, sent_id)
        if key in seen:
            continue
        seen.add(key)
        page_sents = wiki_lookup.get(wiki_url)
        if page_sents is None:
            continue
        text = page_sents.get(sent_id, "").strip()
        if text:
            pool.append(text)
        if len(pool) >= max_samples:
            break

    print(f"Refutes evidence pool: {len(pool)} sentences")
    return pool


def save_corpus(
    passages: list[str],
    passage_ids: list[str],
    distractor_passages: list[str],
    refutes_pool: list[str],
    out_dir: str,
) -> None:
    """Save corpus files to disk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "passages.json", "w") as f:
        json.dump(passages, f)
    with open(out / "passage_ids.json", "w") as f:
        json.dump(passage_ids, f)
    with open(out / "distractor_passages.json", "w") as f:
        json.dump(distractor_passages, f)
    with open(out / "refutes_evidence_pool.json", "w") as f:
        json.dump(refutes_pool, f)

    print(f"Saved corpus to {out_dir}:")
    print(f"  passages.json              — {len(passages)} sentences")
    print(
        f"  distractor_passages.json   — {len(distractor_passages)} distractor sentences"
    )
    print(f"  refutes_evidence_pool.json — {len(refutes_pool)} refutes sentences")


def save_nli_dataset(records: list[dict], out_path: str) -> None:
    """Save NLI dataset as JSON lines."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Saved {len(records)} NLI records to {out_path}")


def load_corpus_from_disk(
    corpus_dir: str,
    distractor_only: bool = False,
) -> tuple[list[str], list[str]]:
    """Load passages from disk.

    Args:
        corpus_dir: Directory containing corpus JSON files.
        distractor_only: If True, return only distractor passages (passage_ids will be []).

    Returns:
        (passages, passage_ids)
    """
    out = Path(corpus_dir)
    if distractor_only:
        with open(out / "distractor_passages.json") as f:
            return json.load(f), []
    with open(out / "passages.json") as f:
        passages = json.load(f)
    with open(out / "passage_ids.json") as f:
        passage_ids = json.load(f)
    return passages, passage_ids


def load_refutes_pool(corpus_dir: str) -> list[str]:
    """Load refutes evidence pool from disk."""
    with open(Path(corpus_dir) / "refutes_evidence_pool.json") as f:
        return json.load(f)
