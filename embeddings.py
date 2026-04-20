"""
embeddings.py

Embeds text using SentenceTransformer and computes pairwise cosine similarity.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

_model = None


def get_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Lazy-load the SentenceTransformer model (singleton)."""
    global _model
    if _model is None:
        print(f"  [Embeddings] Loading model '{model_name}'...")
        _model = SentenceTransformer(model_name)
        print("  [Embeddings] Model loaded.")
    return _model


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Embed a list of texts into dense vectors.

    Args:
        texts: List of strings to embed.
        model_name: SentenceTransformer model to use.

    Returns:
        A (n, d) numpy array of embeddings.
    """
    model = get_model(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute the full pairwise cosine similarity matrix for a set of embeddings.

    Args:
        embeddings: A (n, d) numpy array of embeddings.

    Returns:
        A (n, n) numpy array of pairwise cosine similarities.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, 1e-10)
    sim_matrix = normalized @ normalized.T
    sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
    return sim_matrix


if __name__ == "__main__":
    texts = [
        "Machine learning is a way for computers to learn from data.",
        "ML enables systems to automatically improve from experience.",
        "The sky is blue on a clear day.",
    ]
    emb = embed_texts(texts)
    print(f"Embeddings shape: {emb.shape}")
    sim = cosine_similarity_matrix(emb)
    print("Cosine similarity matrix:")
    print(np.round(sim, 4))
