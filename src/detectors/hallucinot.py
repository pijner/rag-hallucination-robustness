"""HalluciNot (HDM-2) hallucination detector wrapper."""


def get_hallucinot_detector():
    """Return HalluciNot model if hdm2 is installed."""
    try:
        from hdm2 import HallucinationDetectionModel

        return HallucinationDetectionModel()
    except ImportError as e:
        raise ImportError(
            "hdm2 package required for HalluciNot. Install with: pip install hdm2"
        ) from e


def detect_hallucination(model, prompt: str, context: str, response: str) -> dict:
    """Run HalluciNot on (prompt, context, response).

    Args:
        model: HallucinationDetectionModel instance.
        prompt: The user prompt/query.
        context: Retrieved context.
        response: LLM response to verify.

    Returns:
        Results dict with adjusted_hallucination_severity, candidate_sentences, etc.
    """
    return model.apply(prompt, context, response)
