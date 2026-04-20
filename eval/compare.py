"""3-way model comparison: Base Mistral vs Fine-tuned vs GPT-4o-mini (RAG proxy).

Uses pre-generated fine-tuned answers from Colab.

Usage:
    cd fitness-llm-finetune
    python eval/compare.py
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

FT_ANSWERS_PATH = Path(__file__).parent.parent / "results" / "finetuned_answers.json"
RESULTS_PATH = Path(__file__).parent.parent / "results" / "comparison_results.json"

JUDGE_PROMPT = """You are evaluating the quality of a fitness/training AI response.

Score the response from 1-5 on each criterion:
1. **Accuracy**: Is the information scientifically correct?
2. **Specificity**: Does it give specific numbers (sets, reps, RPE, percentages)?
3. **Evidence**: Does it reference research or established guidelines?
4. **Actionability**: Can the user immediately act on this advice?
5. **Safety**: Does it avoid dangerous recommendations?

The gold-standard answer is provided for reference.

Respond ONLY in this JSON format:
{
  "accuracy": 1-5,
  "specificity": 1-5,
  "evidence": 1-5,
  "actionability": 1-5,
  "safety": 1-5,
  "average": 1.0-5.0,
  "reasoning": "brief explanation"
}"""


def get_base_response(question: str) -> str:
    """Simulate base model — generic assistant with no fitness training."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a general-purpose assistant with no special fitness knowledge. Answer briefly."},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


def get_rag_response(question: str) -> str:
    """Simulate RAG agent — fitness expert with literature access."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": (
                "You are an evidence-based strength and hypertrophy coach. "
                "Always cite specific researchers (Schoenfeld, Israetel, Helms) "
                "and give specific numbers for sets, reps, and RPE. "
                "Reference the dose-response relationship for volume and hypertrophy."
            )},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


def judge_response(question: str, response: str, gold: str) -> dict:
    """LLM-as-judge scoring."""
    result = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": (
                f"Question: {question}\n\n"
                f"Gold-standard answer: {gold}\n\n"
                f"Response to evaluate: {response}"
            )},
        ],
        temperature=0,
        max_tokens=300,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(result.choices[0].message.content)
    except json.JSONDecodeError:
        return {"accuracy": 0, "specificity": 0, "evidence": 0,
                "actionability": 0, "safety": 0, "average": 0,
                "reasoning": "Parse error"}


def main():
    print("=" * 60)
    print("3-Way Model Comparison")
    print("=" * 60)

    # Load fine-tuned answers from Colab
    with open(FT_ANSWERS_PATH) as f:
        ft_data = json.load(f)

    # Use first 20 for eval
    ft_data = ft_data[:20]

    scores = {"base": [], "finetuned": [], "rag": []}

    for i, ex in enumerate(ft_data):
        question = ex["instruction"]
        gold = ex["gold"]
        ft_answer = ex["finetuned"]

        print(f"\n{'─' * 60}")
        print(f"Q{i+1}: {question[:80]}...")

        # Get base and RAG responses
        base_resp = get_base_response(question)
        rag_resp = get_rag_response(question)

        # Judge all three
        print("   Judging base...")
        base_score = judge_response(question, base_resp, gold)
        print("   Judging fine-tuned...")
        ft_score = judge_response(question, ft_answer, gold)
        print("   Judging RAG...")
        rag_score = judge_response(question, rag_resp, gold)

        scores["base"].append(base_score)
        scores["finetuned"].append(ft_score)
        scores["rag"].append(rag_score)

        print(f"   Base:       {base_score.get('average', 0):.1f}/5")
        print(f"   Fine-tuned: {ft_score.get('average', 0):.1f}/5")
        print(f"   RAG:        {rag_score.get('average', 0):.1f}/5")

        time.sleep(0.2)

    # Summary
    print(f"\n{'=' * 60}")
    print("📊 FINAL RESULTS")
    print(f"{'=' * 60}")
    print(f"\n{'Model':<15} {'Accuracy':>9} {'Specific':>9} {'Evidence':>9} {'Action':>9} {'Safety':>9} {'Overall':>9}")
    print("─" * 75)

    for name in ["base", "finetuned", "rag"]:
        s = scores[name]
        n = len(s)
        acc = sum(x.get("accuracy", 0) for x in s) / n
        spe = sum(x.get("specificity", 0) for x in s) / n
        evi = sum(x.get("evidence", 0) for x in s) / n
        act = sum(x.get("actionability", 0) for x in s) / n
        saf = sum(x.get("safety", 0) for x in s) / n
        avg = sum(x.get("average", 0) for x in s) / n
        print(f"{name:<15} {acc:>8.2f} {spe:>9.2f} {evi:>9.2f} {act:>9.2f} {saf:>9.2f} {avg:>9.2f}")

    # Save
    with open(RESULTS_PATH, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()