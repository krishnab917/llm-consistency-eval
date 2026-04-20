"""
main.py

LLM Consistency Evaluator — Main Runner

Usage:
    python main.py

This script:
1. Takes a prompt (hardcoded or via input)
2. Calls the LLM n times (llm.py)
3. Embeds responses and computes cosine similarity (embeddings.py)
4. Computes evaluation metrics (evaluate.py)
5. Prints results and shows a cosine similarity heatmap (matplotlib)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from llm import ask_llm
from evaluate import evaluate_responses


def plot_similarity_heatmap(
    sim_matrix: np.ndarray,
    n: int,
    prompt_snippet: str,
    output_path: str = "similarity_heatmap.png",
) -> None:
    """
    Generate and save a heatmap of the cosine similarity matrix.

    Args:
        sim_matrix: (n, n) numpy array of pairwise cosine similarities.
        n: Number of responses.
        prompt_snippet: Short version of the prompt for the title.
        output_path: File path to save the PNG.
    """
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))

    cmap = plt.cm.RdYlGn
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    im = ax.imshow(sim_matrix, cmap=cmap, norm=norm, aspect="auto")

    labels = [f"R{i + 1}" for i in range(n)]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)

    for i in range(n):
        for j in range(n):
            val = sim_matrix[i, j]
            text_color = "black" if 0.3 < val < 0.85 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color=text_color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=11)

    title = f"LLM Response Cosine Similarity Heatmap\nPrompt: \"{prompt_snippet[:60]}{'...' if len(prompt_snippet) > 60 else ''}\""
    ax.set_title(title, fontsize=12, pad=15)
    ax.set_xlabel("Response Index", fontsize=11)
    ax.set_ylabel("Response Index", fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  [Heatmap] Saved to '{output_path}'")


def print_results(prompt: str, responses: list[str], metrics: dict) -> None:
    """Print evaluation results in a readable format."""
    n = len(responses)
    divider = "=" * 60

    print(f"\n{divider}")
    print("  LLM CONSISTENCY EVALUATION RESULTS")
    print(divider)
    print(f"  Prompt : {prompt}")
    print(f"  Samples: {n}")
    print(divider)

    for i, resp in enumerate(responses, 1):
        preview = resp[:120] + ("..." if len(resp) > 120 else "")
        print(f"\n  Response {i}:\n    {preview}")

    print(f"\n{divider}")
    print(f"  Avg Pairwise Similarity : {metrics['avg_pairwise_similarity']:.4f}")
    print(f"  Consistency Score       : {metrics['consistency_score']:.4f}  (0=chaotic, 1=identical)")

    score = metrics["consistency_score"]
    if score >= 0.85:
        label = "HIGH — Very consistent responses"
    elif score >= 0.65:
        label = "MEDIUM — Moderate consistency"
    else:
        label = "LOW — Highly variable responses"
    print(f"  Interpretation          : {label}")
    print(divider)


def main():
    prompt = input("Enter a prompt to evaluate (or press Enter for default): ").strip()
    if not prompt:
        prompt = "Explain what machine learning is in one sentence."

    n_str = input("How many responses to sample? (default 5, max 10): ").strip()
    try:
        n = max(2, min(10, int(n_str)))
    except ValueError:
        n = 5

    print(f"\nRunning evaluation with n={n}...\n")

    print("[Step 1/3] Collecting LLM responses...")
    responses = ask_llm(prompt, n=n)

    print("\n[Step 2/3] Evaluating consistency...")
    metrics = evaluate_responses(responses)

    print("\n[Step 3/3] Generating heatmap...")
    plot_similarity_heatmap(
        sim_matrix=metrics["similarity_matrix"],
        n=n,
        prompt_snippet=prompt,
        output_path="similarity_heatmap.png",
    )

    print_results(prompt, responses, metrics)


if __name__ == "__main__":
    main()
