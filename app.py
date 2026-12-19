import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
import PyPDF2

app = Flask(__name__)
CORS(app)  # Allow frontend to talk to Flask

# Hosted extractive QA model on Hugging Face Inference Providers
# (Override via HF_MODEL env var; requires HF_TOKEN env var.)
HF_MODEL = os.environ.get("HF_MODEL", "deepset/roberta-base-squad2").strip()
HF_PROVIDER = os.environ.get("HF_PROVIDER", "hf-inference").strip()
MAX_CHUNKS = 6
CHUNK_CHARS = 2000
CHUNK_OVERLAP = 300

# In-memory fallback for local/single-process use (frontend also passes context statelessly)
extracted_text = ""


def chunk_text(text, chunk_chars=CHUNK_CHARS, overlap=CHUNK_OVERLAP, max_chunks=MAX_CHUNKS):
    """Split long documents into overlapping character chunks for QA."""
    text = text.strip()
    if len(text) <= chunk_chars:
        return [text]

    chunks = []
    start = 0
    step = max(1, chunk_chars - overlap)
    while start < len(text) and len(chunks) < max_chunks:
        end = start + chunk_chars
        if end < len(text):
            split_at = text.rfind(" ", start + step // 2, end)
            if split_at != -1:
                end = split_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def get_inference_client():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is not set. "
            "Add your Hugging Face token in Vercel Project Settings → Environment Variables."
        )
    return InferenceClient(provider=HF_PROVIDER, api_key=token)


def extract_field(result, key, default=None):
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)


def find_best_answer(question, context):
    """Query Hugging Face Inference API across chunks and return the highest-scoring span."""
    client = get_inference_client()
    chunks = chunk_text(context)

    best_score = float("-inf")
    best_answer = ""

    for chunk in chunks:
        result = client.question_answering(
            question=question,
            context=chunk,
            model=HF_MODEL,
        )
        answer = (extract_field(result, "answer", "") or "").strip()
        score = float(extract_field(result, "score", 0.0) or 0.0)
        if answer and score > best_score:
            best_score = score
            best_answer = answer

    return best_answer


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
    return jsonify({"status": "success", "message": "PDF uploaded successfully", "text": text})


@app.route("/ask-question/", methods=["POST"])
def ask_question():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"status": "error", "message": "Invalid JSON payload."}), 400

    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify({"status": "error", "message": "No question provided"}), 400

    # Prefer stateless context sent by the browser; fall back to in-memory text
    context = str(data.get("context") or "").strip() or extracted_text
    if not context:
        return jsonify({"status": "error", "message": "No text available. Upload a PDF first."}), 400

    try:
        answer = find_best_answer(question, context)
        if not answer:
            return jsonify({"status": "success", "answer": "Could not find an answer in the document."})
        return jsonify({"status": "success", "answer": answer})
    except RuntimeError as e:
        return jsonify({"status": "error", "message": str(e)}), 503
    except HfHubHTTPError as e:
        print(f"Hugging Face API error: {e}")
        status_code = getattr(getattr(e, "response", None), "status_code", 502)
        if status_code == 401:
            msg = "Invalid HF_TOKEN. Check your Hugging Face token in environment variables."
        elif status_code == 404:
            msg = f"Model '{HF_MODEL}' is not available on provider '{HF_PROVIDER}'."
        elif status_code == 429:
            msg = "Hugging Face rate limit reached. Please try again shortly."
        else:
            msg = "Inference API request failed."
        return jsonify({"status": "error", "message": msg}), 502
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"status": "error", "message": "Failed to process question"}), 500


if __name__ == "__main__":
    app.run(debug=True)
