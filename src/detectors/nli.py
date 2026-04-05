"""Cross-encoder NLI verifier for hallucination detection."""

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch


class NLICrossEncoder:
    """NLI-based verifier: claim + context -> entailment score."""

    def __init__(
        self, model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    ):
        """Load NLI model.

        Args:
            model_name: HuggingFace model ID for NLI cross-encoder.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Load in fp32: DeBERTa v3's disentangled attention produces NaN in bf16/fp16 inference
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()

    def predict_batch(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 32,
        device: str | None = None,
    ) -> list[torch.Tensor]:
        """Run batched NLI inference over a list of (claim, context) pairs.

        Args:
            pairs: List of (claim, context) tuples.
            batch_size: Number of pairs per GPU forward pass.
            device: Device to run on. Auto-detected if None.

        Returns:
            List of probability tensors (shape [3]) in the same order as pairs.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)

        all_probs: list[torch.Tensor] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            contexts = [p[1] for p in batch]
            claims = [p[0] for p in batch]
            inputs = self.tokenizer(
                contexts,
                claims,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu()  # shape [B, 3]
            all_probs.extend(probs.unbind(0))
        return all_probs

    def predict(
        self,
        claim: str,
        context: str | list[str],
        device: str | None = None,
        return_all_probs: bool = False,
    ) -> tuple[int, float] | tuple[int, float, torch.Tensor]:
        """Predict whether claim is supported by context.

        Args:
            claim: The claim to verify (hypothesis).
            context: Single passage or list of passages (premise). Lists are joined.
            device: Device to run on (cuda/cpu). Auto-detected if None.
            return_all_probs: If True, also return full probability tensor (shape [3]).

        Returns:
            (predicted_label, confidence) where label: 0=entailment, 1=neutral, 2=contradiction.
            If return_all_probs=True: (predicted_label, confidence, probs_tensor).
        """
        if isinstance(context, list):
            context = " ".join(context)
        # Pass as (premise, hypothesis) pair — tokenizer inserts proper [SEP] boundaries
        inputs = self.tokenizer(
            context, claim, return_tensors="pt", truncation=True, max_length=512
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().cpu()
        pred = int(probs.argmax())
        conf = float(probs[pred])
        if return_all_probs:
            return pred, conf, probs
        return pred, conf
