Fitness LLM Fine-Tuning

Fine-tuned Mistral-7B on sports science Q&A using QLoRA, then benchmarked against the base model and a RAG-based agent to evaluate cost/quality tradeoffs.



A distillation pipeline that teaches a small open-source model (Mistral-7B) to answer evidence-based training questions without needing retrieval at inference time. Training data is generated synthetically via GPT-4 (model distillation).

This is the companion project to [hevy_workout_analysis](https://github.com/pnair0703/hevy_workout_analysis) 



Key Concepts



| QLoRA - Loads the base model in 4-bit precision, attaches small trainable adapters (LoRA), trains only ~0.5% of parameters |
| LoRA - Low-Rank Adaptation — freezes the full model and trains tiny adapter matrices instead |
| Distillation - Using a large model (GPT-4) to generate training data for a smaller model (Mistral-7B) |
| 4-bit quantization - Compresses model weights from 16-bit to 4-bit, cutting memory by 4x so it fits on a free GPU |


RESULTS:
Model            Accuracy  Specific  Evidence    Action    Safety   Overall
───────────────────────────────────────────────────────────────────────────
base                4.25      2.45      2.00      3.85      4.90      3.49
finetuned           4.55      3.35      3.05      4.35      4.85      4.03
rag                 5.00      4.35      4.15      4.85      5.00      4.67