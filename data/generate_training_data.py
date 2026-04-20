"""Generate synthetic sports science Q&A training data via GPT-4 distillation.

Creates 500 instruction/response pairs for fine-tuning.
Covers: volume, programming, deficit training, deloads, exercise selection,
rep ranges, injuries, progressive overload, splits, and nutrition.

Usage:
    python data/generate_training_data.py

Cost: ~$2-3 for 500 examples using gpt-4o-mini
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

OUTPUT_PATH = Path(__file__).parent / "train.jsonl"
TEST_PATH = Path(__file__).parent / "test.jsonl"

# ── Topic categories with example prompts ───────────────────────────

CATEGORIES = [
    {
        "topic": "Training volume and hypertrophy",
        "system": "You are an evidence-based strength and hypertrophy coach. Cite researchers like Schoenfeld, Israetel, and Helms when relevant. Give specific numbers for sets, reps, and RPE.",
        "seed_questions": [
            "How many sets per week do I need for chest growth?",
            "What is minimum effective volume for back?",
            "How do I know if I'm doing too much volume?",
            "What is maximum recoverable volume and why does it matter?",
            "Is 20 sets per week for quads too much?",
        ],
    },
    {
        "topic": "Training during a caloric deficit",
        "system": "You are an evidence-based coach specializing in body recomposition and cutting phases. Reference Helms, Schoenfeld, and Henselmans when relevant.",
        "seed_questions": [
            "Should I reduce volume during a cut?",
            "How do I preserve muscle while losing fat?",
            "My strength is dropping during my cut, is that normal?",
            "How much protein do I need while cutting?",
            "Should I change my training split during a deficit?",
        ],
    },
    {
        "topic": "Progressive overload and plateaus",
        "system": "You are an evidence-based strength coach. Give practical, actionable advice for intermediate to advanced lifters.",
        "seed_questions": [
            "My bench press has been stuck at the same weight for 3 weeks, what should I do?",
            "What are the best ways to progressively overload?",
            "Should I add weight or reps first?",
            "How do I break through a squat plateau?",
            "When should I change exercises vs push through a stall?",
        ],
    },
    {
        "topic": "Exercise selection and programming",
        "system": "You are an evidence-based hypertrophy coach. Recommend specific exercises with sets, reps, and RPE. Explain why each exercise is effective.",
        "seed_questions": [
            "What are the best exercises for building a thick back?",
            "Should I do flat or incline bench press for chest development?",
            "What exercises target the lateral deltoid best?",
            "How should I structure a push pull legs split?",
            "What isolation exercises are worth doing and which are a waste?",
        ],
    },
    {
        "topic": "Deloads and recovery",
        "system": "You are an evidence-based coach specializing in fatigue management and periodization.",
        "seed_questions": [
            "How often should I deload?",
            "What does a proper deload week look like?",
            "How do I know if I need a deload or just more sleep?",
            "Should I still go to the gym during a deload?",
            "What is the difference between a deload and a rest week?",
        ],
    },
    {
        "topic": "Rep ranges and intensity",
        "system": "You are an evidence-based strength and hypertrophy coach. Reference current research on rep ranges and RPE-based training.",
        "seed_questions": [
            "What rep range is best for building muscle?",
            "Should I ever train to failure?",
            "What RPE should I train at for hypertrophy?",
            "Is there a benefit to mixing heavy and light days?",
            "How many reps should I do for compound vs isolation exercises?",
        ],
    },
    {
        "topic": "Injury prevention and training around injuries",
        "system": "You are an evidence-based coach who helps lifters train safely around injuries. Always recommend consulting a medical professional for serious injuries.",
        "seed_questions": [
            "I have shoulder pain when I bench press, what should I do?",
            "How do I train legs with a lower back injury?",
            "Should I stop training completely if I have tendinitis?",
            "What exercises can I do with a wrist injury?",
            "How do I prevent elbow pain from curls?",
        ],
    },
    {
        "topic": "Nutrition for training",
        "system": "You are an evidence-based sports nutrition coach. Give specific macronutrient recommendations with reasoning.",
        "seed_questions": [
            "How much protein do I need per day for muscle growth?",
            "Should I eat before or after training?",
            "What should my macros look like on a bulk?",
            "Is carb timing around workouts important?",
            "How do I set up a moderate caloric deficit without losing muscle?",
        ],
    },
    {
        "topic": "Training frequency and splits",
        "system": "You are an evidence-based coach. Discuss frequency research and practical split design for intermediate lifters.",
        "seed_questions": [
            "Is training each muscle once a week enough?",
            "What is the best training split for 5 days a week?",
            "Should I do full body or a split?",
            "How many times per week should I train chest?",
            "Can I train the same muscle two days in a row?",
        ],
    },
    {
        "topic": "Body composition and recomp",
        "system": "You are an evidence-based body composition coach. Give practical advice backed by research.",
        "seed_questions": [
            "Can I build muscle and lose fat at the same time?",
            "What body fat percentage should I bulk to?",
            "How fast should I lose weight to preserve muscle?",
            "Should I bulk or cut first as a beginner?",
            "How do I know when to stop cutting and start maintaining?",
        ],
    },
]

EXPANSION_PROMPT = """Generate {n} unique questions that a gym-goer might ask about "{topic}".

Rules:
- Questions should range from beginner to advanced
- Include specific scenarios (e.g. "I weigh 170 lbs and am cutting at 2500 cal...")
- Mix short direct questions with detailed situational ones
- Don't repeat the seed questions provided below
- Return ONLY a JSON array of strings, nothing else

Seed questions (don't repeat these):
{seeds}"""


def expand_questions(topic: str, seeds: list[str], n: int = 45) -> list[str]:
    """Use GPT-4o-mini to generate more questions for a topic."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": EXPANSION_PROMPT.format(
                n=n, topic=topic, seeds=json.dumps(seeds)
            )},
        ],
        temperature=0.9,
        max_tokens=2000,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    try:
        data = json.loads(raw)
        # Handle both {"questions": [...]} and direct [...]
        if isinstance(data, dict):
            questions = data.get("questions", list(data.values())[0])
        else:
            questions = data
        return questions[:n]
    except (json.JSONDecodeError, KeyError):
        print(f"  ⚠️ Failed to parse expansion for {topic}, using seeds only")
        return []


def generate_answer(question: str, system: str) -> str:
    """Generate a high-quality answer using GPT-4o-mini."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
        max_tokens=500,
    )
    return response.choices[0].message.content.strip()


def main():
    print("=" * 60)
    print("Generating Sports Science Training Data")
    print("=" * 60)

    all_examples = []

    for cat in CATEGORIES:
        topic = cat["topic"]
        system = cat["system"]
        seeds = cat["seed_questions"]

        print(f"\n📚 {topic}")
        print(f"   Expanding {len(seeds)} seed questions...")

        # Expand to ~50 questions per category (5 seeds + 45 generated)
        expanded = expand_questions(topic, seeds, n=45)
        all_questions = seeds + expanded
        print(f"   Total questions: {len(all_questions)}")

        # Generate answers
        for i, question in enumerate(all_questions):
            answer = generate_answer(question, system)
            all_examples.append({
                "instruction": question,
                "response": answer,
                "topic": topic,
            })

            if (i + 1) % 10 == 0:
                print(f"   Generated {i + 1}/{len(all_questions)} answers")

            # Small delay to avoid rate limits
            time.sleep(0.1)

    print(f"\n✅ Total examples: {len(all_examples)}")

    # Shuffle and split into train/test
    import random
    random.seed(42)
    random.shuffle(all_examples)

    test_size = 50
    test_set = all_examples[:test_size]
    train_set = all_examples[test_size:]

    # Save as JSONL
    with open(OUTPUT_PATH, "w") as f:
        for ex in train_set:
            f.write(json.dumps(ex) + "\n")

    with open(TEST_PATH, "w") as f:
        for ex in test_set:
            f.write(json.dumps(ex) + "\n")

    print(f"   Train: {len(train_set)} examples → {OUTPUT_PATH}")
    print(f"   Test:  {len(test_set)} examples → {TEST_PATH}")
    print(f"\n{'=' * 60}")
    print("Data generation complete! ✅")
    print("Next: upload train.jsonl to Colab for fine-tuning.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
