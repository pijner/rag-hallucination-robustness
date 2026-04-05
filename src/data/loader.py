"""Load FEVER dataset and wiki_pages from HuggingFace."""

from datasets import load_dataset


def load_fever(split: str = "labelled_dev", config: str = "v1.0"):
    """Load FEVER claims dataset.

    Args:
        split: Dataset split (e.g. train, labelled_dev, paper_dev).
        config: FEVER version (v1.0 or v2.0).

    Returns:
        HuggingFace Dataset with claim, label, evidence_wiki_url, etc.
    """
    return load_dataset("fever/fever", config, split=split, trust_remote_code=True)


def load_wiki_pages():
    """Load FEVER Wikipedia pages for retrieval.

    Returns:
        HuggingFace Dataset with wiki page text and metadata.
    """
    return load_dataset(
        "fever/fever", "wiki_pages", split="wikipedia_pages", trust_remote_code=True
    )
