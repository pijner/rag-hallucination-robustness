"""Dense retrieval using sentence-transformers + FAISS."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class DenseRetriever:
    """Dense bi-encoder retriever over a corpus of passages.

    Encodes passages with a sentence-transformer model and stores them in a
    FAISS flat inner-product index (normalised embeddings → cosine similarity).

    Provides the same retrieve(query, k) interface as other retrievers.
    """

    DEFAULT_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"

    def __init__(
        self,
        passages: list[str],
        model_name: str = DEFAULT_MODEL,
        index_path: str | None = None,
        batch_size: int = 256,
        device: str | None = None,
    ):
        """Load or build a FAISS index for the given passages.

        Args:
            passages: Corpus passages (same order as passage_ids).
            model_name: HuggingFace sentence-transformer model ID.
            index_path: If given, try to load a pre-built index from this path.
                        Falls back to building in memory if file not found.
            batch_size: Encoding batch size.
            device: 'cuda' / 'cpu'; auto-detected if None.
        """
        import faiss
        from sentence_transformers import SentenceTransformer

        self.passages = passages
        self.model_name = model_name

        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self._model = SentenceTransformer(model_name, device=device)

        loaded = False
        if index_path is not None:
            idx_file = Path(index_path)
            if idx_file.exists():
                self._index = faiss.read_index(str(idx_file))
                loaded = True
                print(
                    f"Loaded FAISS index from {idx_file} ({self._index.ntotal} vectors)"
                )

        if not loaded:
            print(f"Building FAISS index for {len(passages)} passages on {device}...")
            embeddings = self._model.encode(
                passages,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(
                dim
            )  # inner product on L2-normalised vectors = cosine
            self._index.add(embeddings.astype(np.float32))
            print(f"FAISS index built: {self._index.ntotal} vectors, dim={dim}")

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Retrieve top-k passages for a query.

        Args:
            query: Claim or query string.
            k: Number of passages to return.

        Returns:
            List of (passage, score) tuples sorted by descending cosine similarity.
        """
        q_emb = self._model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        scores, indices = self._index.search(q_emb, k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append((self.passages[idx], float(score)))
        return results

    def save_index(self, index_path: str) -> None:
        """Save FAISS index to disk."""
        import faiss

        faiss.write_index(self._index, str(index_path))
        print(f"FAISS index saved to {index_path}")

    @classmethod
    def build_and_save(
        cls,
        passages: list[str],
        out_dir: str,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 256,
        device: str | None = None,
    ) -> "DenseRetriever":
        """Build index, save to out_dir/faiss.index, return retriever.

        Also saves out_dir/dense_model_name.txt so loading code knows which
        model was used to encode the index.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        retriever = cls(
            passages, model_name=model_name, batch_size=batch_size, device=device
        )
        index_path = out / "faiss.index"
        retriever.save_index(str(index_path))
        (out / "dense_model_name.txt").write_text(model_name)
        return retriever

    @classmethod
    def load(
        cls,
        passages: list[str],
        corpus_dir: str,
        batch_size: int = 256,
        device: str | None = None,
    ) -> "DenseRetriever":
        """Load a pre-built index from corpus_dir/faiss.index.

        Reads model name from corpus_dir/dense_model_name.txt if present.
        """
        out = Path(corpus_dir)
        model_name = cls.DEFAULT_MODEL
        name_file = out / "dense_model_name.txt"
        if name_file.exists():
            model_name = name_file.read_text().strip()
        return cls(
            passages,
            model_name=model_name,
            index_path=str(out / "faiss.index"),
            batch_size=batch_size,
            device=device,
        )
