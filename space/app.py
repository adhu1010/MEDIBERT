import os
import gradio as gr
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Adhu46/clinicalbert-qa-final").strip()

print(f"Loading QA model from: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID)
model.eval()
print("Model loaded and ready.")


def find_best_answer(question, context, max_length=512, stride=128, max_answer_len=50):
    """Run extractive QA across sliding windows and return the best context span."""
    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        padding="max_length",
    )
    inputs.pop("overflow_to_sample_mapping", None)
    if getattr(model.config, "model_type", "") == "distilbert":
        inputs.pop("token_type_ids", None)
    model_inputs = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}

    best_score = float("-inf")
    best_span_ids = None

    num_chunks = model_inputs["input_ids"].size(0)
    with torch.no_grad():
        for i in range(num_chunks):
            chunk = {k: v[i : i + 1] for k, v in model_inputs.items()}
            outputs = model(**chunk)

            sequence_ids = inputs.sequence_ids(i)
            context_indices = [idx for idx, seq_id in enumerate(sequence_ids) if seq_id == 1]
            if not context_indices:
                continue

            ctx_start, ctx_end = context_indices[0], context_indices[-1]
            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]

            ctx_mask = torch.zeros(start_logits.shape, dtype=torch.bool, device=start_logits.device)
            ctx_mask[ctx_start : ctx_end + 1] = True
            s_logits = start_logits.masked_fill(~ctx_mask, float("-inf"))
            e_logits = end_logits.masked_fill(~ctx_mask, float("-inf"))

            scores = s_logits.unsqueeze(1) + e_logits.unsqueeze(0)
            seq_len = scores.size(0)
            idx = torch.arange(seq_len, device=scores.device)
            valid_span = (idx.unsqueeze(1) <= idx.unsqueeze(0)) & (
                idx.unsqueeze(0) - idx.unsqueeze(1) < max_answer_len
            )
            scores = scores.masked_fill(~valid_span, float("-inf"))

            flat_idx = torch.argmax(scores).item()
            score = scores.view(-1)[flat_idx].item()
            if score > best_score:
                best_score = score
                start_idx = flat_idx // seq_len
                end_idx = flat_idx % seq_len
                best_span_ids = chunk["input_ids"][0][start_idx : end_idx + 1]

    if best_span_ids is None:
        return ""

    return tokenizer.decode(best_span_ids, skip_special_tokens=True).strip()


def ask_qa(question, context):
    question = (question or "").strip()
    context = (context or "").strip()
    if not question:
        return "Please provide a question."
    if not context:
        return "Please provide medical text context."
    answer = find_best_answer(question, context)
    return answer or "Could not find an answer in the document."


demo = gr.Interface(
    fn=ask_qa,
    inputs=[
        gr.Textbox(label="Question", placeholder="What was the patient diagnosed with?"),
        gr.Textbox(label="Medical Context", lines=10, placeholder="Paste medical document text here..."),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="MediBERT QA API",
    description=f"Extractive clinical QA powered by `{MODEL_ID}`.",
    api_name="ask",
)

if __name__ == "__main__":
    demo.launch()
