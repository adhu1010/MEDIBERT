import json
import os
import urllib.error
import urllib.request
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
import PyPDF2

app = Flask(__name__)
CORS(app)  # Allow frontend to talk to Flask

# Primary backend (recommended): your own Hugging Face Space Docker API URL
# e.g. QA_API_URL=https://adhu1010-medibert-qa.hf.space
QA_API_URL = os.environ.get("QA_API_URL", "").strip().rstrip("/")
SPACE_API_KEY = os.environ.get("SPACE_API_KEY", "").strip()

# Fallback backend: Hugging Face Inference Providers (used when QA_API_URL is unset)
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


def parse_gradio_sse(lines):
    """Extract the final answer from a Gradio /gradio_api/call/* SSE stream."""
    event = None
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else raw_line.strip()
        if line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            payload_str = line[len("data:") :].strip()
            if event == "complete":
                data = json.loads(payload_str)
                if isinstance(data, list) and data:
                    return str(data[0]).strip()
                return ""
            if event == "error":
                raise RuntimeError(f"QA Space error: {payload_str}")
    raise RuntimeError("Did not receive a complete response from QA Space.")


def call_space_api(question, context):
    """Forward QA request to a free Gradio Hugging Face Space (QA_API_URL)."""
    base_url = QA_API_URL.rstrip("/")
    call_url = f"{base_url}/gradio_api/call/ask"
    headers = {"Content-Type": "application/json"}
    bearer = SPACE_API_KEY or os.environ.get("HF_TOKEN", "").strip()
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"

    payload = json.dumps({"data": [question, context]}).encode("utf-8")
    req = urllib.request.Request(call_url, data=payload, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            job = json.loads(resp.read().decode("utf-8"))
        event_id = job.get("event_id")
        if not event_id:
            raise RuntimeError("QA Space did not return an event_id.")

        result_headers = {"Authorization": headers["Authorization"]} if "Authorization" in headers else {}
        result_req = urllib.request.Request(
            f"{call_url}/{event_id}", headers=result_headers, method="GET"
        )
        with urllib.request.urlopen(result_req, timeout=90) as resp:
            return parse_gradio_sse(resp)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise RuntimeError("Unauthorized by QA_API_URL. Check SPACE_API_KEY / HF_TOKEN.") from e
        raise RuntimeError(f"QA Space returned HTTP {e.code}.") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            "Could not reach QA_API_URL (the Space may be waking up—try again shortly)."
        ) from e


def find_best_answer(question, context):
    """Use custom HF Space API when QA_API_URL is set, otherwise HF Inference Providers."""
    if QA_API_URL:
        return call_space_api(question, context)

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
