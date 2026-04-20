"""
evaluate.py

Evaluation metrics for LLM response consistency.
Computes average pairwise similarity and a normalized consistency score.
"""

import numpy as np
from embeddings import embed_texts, cosine_similarity_matrix


def average_pairwise_similarity(sim_matrix: np.ndarray) -> float:
    """
    Compute the average off-diagonal cosine similarity in the matrix.
    (Excludes self-similarity values on the diagonal.)

    Args:
        sim_matrix: A (n, n) cosine similarity matrix.

    Returns:
        Mean pairwise similarity as a float in [-1, 1].
    """
    n = sim_matrix.shape[0]
    if n < 2:
        return 1.0
    mask = ~np.eye(n, dtype=bool)
    off_diagonal = sim_matrix[mask]
    return float(np.mean(off_diagonal))


def consistency_score(sim_matrix: np.ndarray) -> float:
    """
    Normalize the average pairwise similarity to a [0, 1] score.
    A score of 1.0 means all responses are identical; 0.0 means maximally dissimilar.

    Args:
        sim_matrix: A (n, n) cosine similarity matrix.

    Returns:
        Consistency score in [0, 1].
    """
    avg = average_pairwise_similarity(sim_matrix)
    score = (avg + 1.0) / 2.0
    return float(np.clip(score, 0.0, 1.0))


def evaluate_responses(responses: list[str]) -> dict:
    """
    Full evaluation pipeline: embed responses, compute similarity matrix,
    and return all metrics.

    Args:
        responses: List of LLM responses to evaluate.

    Returns:
        Dictionary with keys:
          - embeddings: np.ndarray
          - similarity_matrix: np.ndarray
          - avg_pairwise_similarity: float
          - consistency_score: float
    """
    print(f"  [Evaluate] Embedding {len(responses)} responses...")
    embeddings = embed_texts(responses)
    sim_matrix = cosine_similarity_matrix(embeddings)
    avg_sim = average_pairwise_similarity(sim_matrix)
    score = consistency_score(sim_matrix)

    print(f"  [Evaluate] Avg pairwise similarity: {avg_sim:.4f}")
    print(f"  [Evaluate] Consistency score:       {score:.4f}")

    return {
        "embeddings": embeddings,
        "similarity_matrix": sim_matrix,
        "avg_pairwise_similarity": avg_sim,
        "consistency_score": score,
    }


if __name__ == "__main__":
    sample_responses = [
        "Machine learning is a field of AI that enables computers to learn from data.",
        "ML is a subset of artificial intelligence where algorithms improve through experience.",
        "Machine learning allows systems to learn patterns from data without being explicitly programmed.",
        "It is an AI technique where models are trained on data to make predictions.",
        "Machine learning is the science of getting computers to act without being explicitly programmed.",
    ]
    result = evaluate_responses(sample_responses)
    print(f"\nConsistency Score: {result['consistency_score']:.4f}")
