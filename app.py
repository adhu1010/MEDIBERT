import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import PyPDF2

app = Flask(__name__)
CORS(app)  # Allow frontend to talk to Flask

# Load fine-tuned BERT model (local directory if present, otherwise Hugging Face fallback)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "clinicalbert-qa-final")
FALLBACK_HF_MODEL = "jon-t/Bio_ClinicalBERT_QA"

env_model = os.environ.get("MODEL_DIR", "").strip()
if env_model:
    MODEL_DIR = env_model
elif os.path.isdir(DEFAULT_MODEL_DIR):
    MODEL_DIR = DEFAULT_MODEL_DIR
else:
    MODEL_DIR = FALLBACK_HF_MODEL
    print(
        f"Local model not found at '{DEFAULT_MODEL_DIR}'. "
        f"Falling back to Hugging Face model '{MODEL_DIR}'."
    )

print(f"Loading QA model from: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_DIR)
model.eval()

# Temporary storage for extracted text
extracted_text = ""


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
    # Remove non-model key while keeping BatchEncoding sequence_ids available
    inputs.pop("overflow_to_sample_mapping", None)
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

            # Restrict candidate tokens to the context passage only
            ctx_mask = torch.zeros(start_logits.shape, dtype=torch.bool, device=start_logits.device)
            ctx_mask[ctx_start : ctx_end + 1] = True
            s_logits = start_logits.masked_fill(~ctx_mask, float("-inf"))
            e_logits = end_logits.masked_fill(~ctx_mask, float("-inf"))

            # Enforce start <= end and cap span length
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


# Serve Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Serve QA Page
@app.route("/qa")
def qa_page():
    return render_template("qa.html")


@app.route("/upload-pdf/", methods=["POST"])
def upload_pdf():
    global extracted_text

    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400

    pdf_file = request.files["file"]

    if pdf_file.filename == "":
        return jsonify({"status": "error", "message": "No selected file"}), 400

    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = " ".join(
            page.extract_text() for page in pdf_reader.pages if page.extract_text()
        )
    except Exception as e:
        print(f"PDF extraction error: {e}")
        return jsonify({"status": "error", "message": "Failed to read PDF file."}), 400

    if not text.strip():
        return jsonify({"status": "error", "message": "Could not extract text from the PDF."}), 400

    extracted_text = text
    return jsonify({"status": "success", "message": "PDF uploaded successfully", "text": extracted_text})


@app.route("/ask-question/", methods=["POST"])
def ask_question():
    data = request.get_json(silent=True)
    print(f"Received Request: {data}")

    if not extracted_text:
        return jsonify({"status": "error", "message": "No text available. Upload a PDF first."}), 400

    if not isinstance(data, dict):
        return jsonify({"status": "error", "message": "Invalid JSON payload."}), 400

    question = str(data.get("question", "")).strip()

    if not question:
        return jsonify({"status": "error", "message": "No question provided"}), 400

    try:
        answer = find_best_answer(question, extracted_text)
        if not answer:
            return jsonify({"status": "success", "answer": "Could not find an answer in the document."})
        return jsonify({"status": "success", "answer": answer})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"status": "error", "message": "Failed to process question"}), 500


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
