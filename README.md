# LLM Consistency Evaluator

A structured experiment that measures how consistently a language model answers the same prompt. Sends a prompt to an LLM multiple times, embeds the responses using a sentence transformer, computes pairwise cosine similarity, and outputs a consistency score with a heatmap visualization.

---

## What it does

1. Sends the same prompt to an LLM `n` times (repeated sampling)
2. Embeds each response using `sentence-transformers`
3. Computes a full pairwise cosine similarity matrix
4. Outputs an average pairwise similarity score and a normalized consistency score (0–1)
5. Generates a heatmap of the similarity matrix using `matplotlib`

---

## File structure

```
llm.py          # LLM calls — ask_llm(prompt, n) returns n independent responses
embeddings.py   # SentenceTransformer embeddings + cosine_similarity_matrix()
evaluate.py     # average_pairwise_similarity() and consistency_score()
main.py         # Full pipeline runner — prints results, saves heatmap PNG
```

---

## Setup

```bash
pip install openai sentence-transformers scikit-learn matplotlib numpy
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY=your_key_here
```

---

## Run

```bash
python main.py
```

You will be prompted to enter a prompt and choose how many responses to sample (2–10). The script will:

- Print all responses
- Print the consistency score and average pairwise similarity
- Save `similarity_heatmap.png` to the current directory

---

## Example output

```
Prompt: Explain what machine learning is in one sentence.
Samples: 5

[Step 1/3] Collecting LLM responses...
[Step 2/3] Evaluating consistency...
[Step 3/3] Generating heatmap...

============================================================
  LLM CONSISTENCY EVALUATION RESULTS
============================================================
  Avg Pairwise Similarity : 0.8741
  Consistency Score       : 0.9371  (0=chaotic, 1=identical)
  Interpretation          : HIGH — Very consistent responses
============================================================
```

---

## Metrics

| Metric | Description |
|---|---|
| Avg Pairwise Similarity | Mean cosine similarity across all response pairs (excludes diagonal) |
| Consistency Score | Normalized to [0, 1] — higher means more reproducible output |

---

## Heatmap

The similarity heatmap shows cosine similarity between every pair of responses. Green = highly similar, red = divergent.

![Similarity Heatmap](similarity_heatmap.png)
