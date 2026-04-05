"""Retrieval corruption strategies for robustness experiments."""


def distractor_injection(
    retrieved: list[str], distractors: list[str], ratio: float = 0.5
) -> list[str]:
    """Inject irrelevant passages (distractors) into retrieved context.

    Args:
        retrieved: Retrieved evidence passages.
        distractors: Pool of irrelevant passages to inject.
        ratio: Fraction of retrieved to replace with distractors (0.0 to 1.0).

    Returns:
        Corrupted context with distractors mixed in.
    """
    n_inject = int(round(len(retrieved) * ratio))
    n_inject = min(n_inject, len(distractors))
    # Replace last n_inject positions with distractors
    result = list(retrieved)
    for i in range(n_inject):
        result[-(i + 1)] = distractors[i % len(distractors)]
    return result


def evidence_dropout(retrieved: list[str], dropout_rate: float = 0.5) -> list[str]:
    """Randomly drop evidence passages (simulate missing retrieval).

    Args:
        retrieved: Retrieved evidence passages.
        dropout_rate: Probability of dropping each passage.

    Returns:
        Subset of retrieved passages with some dropped.
    """
    import random

    return [p for p in retrieved if random.random() > dropout_rate]


def contradictory_distractor(
    retrieved: list[str], contradictory: list[str], count: int = 1
) -> list[str]:
    """Insert contradictory passages into context.

    Args:
        retrieved: Retrieved evidence passages.
        contradictory: Passages that contradict the evidence.
        count: Number of contradictory passages to insert.

    Returns:
        Context with contradictory passages appended.
    """
    result = list(retrieved)
    for i in range(min(count, len(contradictory))):
        result.append(contradictory[i])
    return result


def position_perturbation(retrieved: list[str], shuffle: bool = True) -> list[str]:
    """Perturb the position of evidence within the context.

    Args:
        retrieved: Retrieved evidence passages.
        shuffle: If True, randomly shuffle order; otherwise just rotate.

    Returns:
        Reordered passages.
    """
    import random

    result = list(retrieved)
    if shuffle:
        random.shuffle(result)
    return result
