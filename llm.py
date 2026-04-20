"""
llm.py

Handles LLM API calls. Sends a prompt n times and returns n independent responses.
"""

import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("AI_INTEGRATIONS_OPENAI_API_KEY", ""),
    base_url=os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL", "https://api.openai.com/v1"),
)


def ask_llm(prompt: str, n: int = 5, model: str = "gpt-4o-mini") -> list[str]:
    """
    Send a prompt to the LLM n times and return n independent responses.

    Args:
        prompt: The input prompt to evaluate.
        n: Number of independent samples to draw.
        model: The model to use.

    Returns:
        A list of n string responses.
    """
    responses = []
    for i in range(n):
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        content = completion.choices[0].message.content or ""
        responses.append(content.strip())
        print(f"  [LLM] Response {i + 1}/{n} collected ({len(content)} chars)")
    return responses


if __name__ == "__main__":
    sample_prompt = "Explain what machine learning is in one sentence."
    print(f"Prompt: {sample_prompt}\n")
    results = ask_llm(sample_prompt, n=3)
    for idx, r in enumerate(results, 1):
        print(f"Response {idx}: {r}\n")
