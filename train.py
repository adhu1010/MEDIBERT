"""
Rebuild ./clinicalbert-qa-final using the exact original setup found in medibert/mp/:
  - Base model: medicalai/ClinicalBERT (DistilBERT-based, lowercase)
  - Datasets:   medibert/mp/train 2.json (13,162 valid QAs)
                medibert/mp/test 2.json  (3,231 valid QAs)
  - Metrics:    Exact Match (EM) and token-level F1

Example usage:
    python train.py
    python train.py --epochs 3 --batch-size 4 --grad-accum 2
    python train.py --base-model emilyalsentzer/Bio_ClinicalBERT --output-dir ./clinicalbert-qa-final
    python train.py --medquad-csv path/to/medquad.csv
    python train.py --hf-dataset rajpurkar/squad --max-samples 10000
"""

import argparse
import csv
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DefaultDataCollator,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SQUAD_TRAIN = os.path.join(BASE_DIR, "medibert", "mp", "train 2.json")
DEFAULT_SQUAD_VAL = os.path.join(BASE_DIR, "medibert", "mp", "test 2.json")


def compute_metrics(p: EvalPrediction):
    """Calculate span-level Exact Match and F1 (adapted from medibert/mp/evaluate.py)."""
    start_logits, end_logits = p.predictions
    start_positions, end_positions = p.label_ids[0], p.label_ids[1]

    pred_starts = np.argmax(start_logits, axis=1)
    pred_ends = np.argmax(end_logits, axis=1)

    exact_matches = np.logical_and(
        pred_starts == start_positions,
        pred_ends == end_positions,
    ).mean()

    f1_scores = []
    for pred_s, pred_e, true_s, true_e in zip(pred_starts, pred_ends, start_positions, end_positions):
        pred_span = set(range(int(pred_s), int(pred_e) + 1)) if pred_e >= pred_s else set()
        true_span = set(range(int(true_s), int(true_e) + 1)) if true_e >= true_s else set()

        overlap = len(pred_span & true_span)
        precision = overlap / len(pred_span) if pred_span else 0.0
        recall = overlap / len(true_span) if true_span else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    return {
        "exact_match": float(exact_matches),
        "f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
    }


def load_squad_json_examples(json_path, max_samples=0, seed=42):
    """Load and validate a SQuAD-format JSON file (like medibert/mp/train 2.json)."""
    with open(json_path, encoding="utf-8") as f:
        squad_data = json.load(f)

    examples = []
    skipped = 0
    for entry in squad_data.get("data", []):
        for para in entry.get("paragraphs", []):
            context = para.get("context", "")
            if not context.strip():
                continue
            for qa in para.get("qas", []):
                question = (qa.get("question") or "").strip()
                answers = qa.get("answers") or []
                if not question or not answers:
                    skipped += 1
                    continue
                first = answers[0]
                ans_text = first.get("text", "")
                ans_start = first.get("answer_start", -1)
                if (
                    not ans_text
                    or ans_start < 0
                    or context[ans_start : ans_start + len(ans_text)] != ans_text
                ):
                    skipped += 1
                    continue
                examples.append(
                    {
                        "id": str(qa.get("id", len(examples))),
                        "question": question,
                        "context": context,
                        "answers": {"text": [ans_text], "answer_start": [ans_start]},
                    }
                )

    if max_samples > 0 and len(examples) > max_samples:
        random.Random(seed).shuffle(examples)
        examples = examples[:max_samples]

    print(f"Loaded {len(examples)} valid QA examples from '{json_path}' (skipped {skipped}).")
    return examples


def build_medquad_examples(csv_path, seed=42, max_context_answers=4, max_answer_chars=600, max_samples=0):
    """Convert raw Kaggle medquad.csv into multi-answer SQuAD-style extractive examples."""
    rng = random.Random(seed)
    by_focus = defaultdict(list)
    rows = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            focus = (row.get("focus_area") or "general").strip()
            if not question or not answer:
                continue
            if len(answer) > max_answer_chars:
                answer = answer[:max_answer_chars].rsplit(" ", 1)[0].strip()
            if not answer:
                continue
            rows.append((question, answer, focus))
            by_focus[focus].append(answer)

    rng.shuffle(rows)
    if max_samples > 0:
        rows = rows[:max_samples]

    examples = []
    for idx, (question, answer, focus) in enumerate(rows):
        distractors = [a for a in by_focus[focus] if a != answer]
        chosen = (
            rng.sample(distractors, k=min(len(distractors), max_context_answers - 1))
            if distractors
            else []
        )
        passages = [answer] + chosen
        rng.shuffle(passages)
        context = "\n\n".join(passages)
        answer_start = context.find(answer)
        if answer_start == -1:
            continue

        examples.append(
            {
                "id": str(idx),
                "question": question,
                "context": context,
                "answers": {"text": [answer], "answer_start": [answer_start]},
            }
        )

    return examples


def make_preprocess_fn(tokenizer, max_length=384, stride=128):
    def preprocess_training_examples(examples):
        questions = [q.strip() for q in examples["question"]]
        inputs = tokenizer(
            questions,
            examples["context"],
            max_length=max_length,
            truncation="only_second",
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        offset_mapping = inputs.pop("offset_mapping")
        sample_map = inputs.pop("overflow_to_sample_mapping")
        answers = examples["answers"]
        has_token_type_ids = "token_type_ids" in inputs

        result = {
            "input_ids": [],
            "attention_mask": [],
            "start_positions": [],
            "end_positions": [],
        }
        if has_token_type_ids:
            result["token_type_ids"] = []

        for i, offsets in enumerate(offset_mapping):
            sample_idx = sample_map[i]
            answer = answers[sample_idx]
            if not answer["answer_start"]:
                continue

            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            sequence_ids = inputs.sequence_ids(i)

            # Find start and end token indices of the context passage (seq_id == 1)
            context_start = 0
            while context_start < len(sequence_ids) and sequence_ids[context_start] != 1:
                context_start += 1
            context_end = len(sequence_ids) - 1
            while context_end >= 0 and sequence_ids[context_end] != 1:
                context_end -= 1

            # Skip windows that do not contain the full answer span (avoids ~90% empty [CLS] windows
            # and cuts training time by ~10x, matching original medibert/mp/preprocess_squad.py)
            if (
                context_start >= len(sequence_ids)
                or context_end < context_start
                or offsets[context_start][0] > start_char
                or offsets[context_end][1] < end_char
            ):
                continue

            idx = context_start
            while idx <= context_end and offsets[idx][0] <= start_char:
                idx += 1
            start_pos = idx - 1

            idx = context_end
            while idx >= context_start and offsets[idx][1] >= end_char:
                idx -= 1
            end_pos = idx + 1

            if start_pos > end_pos:
                continue

            result["input_ids"].append(inputs["input_ids"][i])
            result["attention_mask"].append(inputs["attention_mask"][i])
            if has_token_type_ids:
                result["token_type_ids"].append(inputs["token_type_ids"][i])
            result["start_positions"].append(start_pos)
            result["end_positions"].append(end_pos)

        return result

    return preprocess_training_examples


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ClinicalBERT for extractive QA.")
    parser.add_argument(
        "--squad-train",
        type=str,
        default=DEFAULT_SQUAD_TRAIN if os.path.isfile(DEFAULT_SQUAD_TRAIN) else "",
        help="Path to SQuAD-format training JSON (default: medibert/mp/train 2.json).",
    )
    parser.add_argument(
        "--squad-val",
        type=str,
        default=DEFAULT_SQUAD_VAL if os.path.isfile(DEFAULT_SQUAD_VAL) else "",
        help="Path to SQuAD-format validation JSON (default: medibert/mp/test 2.json).",
    )
    parser.add_argument("--medquad-csv", type=str, default="", help="Path to raw Kaggle medquad.csv.")
    parser.add_argument("--hf-dataset", type=str, default="", help="Optional HF dataset ID (e.g. 'rajpurkar/squad').")
    parser.add_argument(
        "--base-model",
        type=str,
        default="medicalai/ClinicalBERT",
        help="Pre-trained checkpoint to fine-tune (original repo uses medicalai/ClinicalBERT).",
    )
    parser.add_argument("--output-dir", type=str, default="./clinicalbert-qa-final")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=0, help="Limit samples per split (0 = use all).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default="",
        help="Optional Hugging Face repo ID to upload the trained model (e.g. 'adhu1010/clinicalbert-qa-final').",
    )
    args = parser.parse_args()

    if args.medquad_csv:
        print(f"Loading MedQuAD CSV from {args.medquad_csv}...")
        examples = build_medquad_examples(args.medquad_csv, seed=args.seed, max_samples=args.max_samples)
        split = Dataset.from_list(examples).train_test_split(test_size=0.1, seed=args.seed)
        train_raw, eval_raw = split["train"], split["test"]
    elif args.hf_dataset:
        print(f"Loading Hugging Face dataset {args.hf_dataset}...")
        ds = load_dataset(args.hf_dataset)
        train_raw = ds["train"]
        eval_raw = ds.get("validation")
        if args.max_samples > 0:
            train_raw = train_raw.shuffle(seed=args.seed).select(range(min(args.max_samples, len(train_raw))))
        if eval_raw is None:
            split = train_raw.train_test_split(test_size=0.1, seed=args.seed)
            train_raw, eval_raw = split["train"], split["test"]
    elif args.squad_train:
        train_examples = load_squad_json_examples(args.squad_train, max_samples=args.max_samples, seed=args.seed)
        train_raw = Dataset.from_list(train_examples)
        if args.squad_val:
            val_max = max(1, args.max_samples // 4) if args.max_samples > 0 else 0
            eval_examples = load_squad_json_examples(args.squad_val, max_samples=val_max, seed=args.seed)
            eval_raw = Dataset.from_list(eval_examples)
        else:
            split = train_raw.train_test_split(test_size=0.1, seed=args.seed)
            train_raw, eval_raw = split["train"], split["test"]
    else:
        parser.error("No dataset found. Provide --squad-train, --medquad-csv, or --hf-dataset.")

    print(f"Loading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForQuestionAnswering.from_pretrained(args.base_model)

    preprocess_fn = make_preprocess_fn(tokenizer, max_length=args.max_length, stride=args.stride)
    train_ds = train_raw.map(preprocess_fn, batched=True, remove_columns=train_raw.column_names)
    eval_ds = eval_raw.map(preprocess_fn, batched=True, remove_columns=eval_raw.column_names)

    use_fp16 = torch.cuda.is_available()
    print(f"Tokenized train windows: {len(train_ds)}, eval windows: {len(eval_ds)}, fp16={use_fp16}")

    training_args = TrainingArguments(
        output_dir="./clinicalbert-qa-results",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        label_names=["start_positions", "end_positions"],
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=use_fp16,
        seed=args.seed,
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DefaultDataCollator(),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    final_metrics = trainer.evaluate()
    print(f"Final evaluation results: {final_metrics}")

    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned model and tokenizer to '{args.output_dir}'.")

    if args.push_to_hub:
        repo_id = args.push_to_hub.strip()
        hf_token = os.environ.get("HF_TOKEN") or None
        print(f"Pushing model and tokenizer to Hugging Face Hub: {repo_id}")
        trainer.model.push_to_hub(repo_id, token=hf_token)
        tokenizer.push_to_hub(repo_id, token=hf_token)
        print(f"Upload complete: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
