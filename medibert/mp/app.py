from flask import Flask, request, jsonify,render_template
from flask_cors import CORS
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import PyPDF2
from context.reference_generator import initialise
app = Flask(__name__)
CORS(app)  # Allow frontend to talk to Flask

# Load fine-tuned BERT model
MODEL_DIR = "./clinicalbert-qa-final"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_DIR)

# Temporary storage for extracted text
extracted_text = ""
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
    else:
        initialise(pdf_file)  # Call the initialise function with the filename

    # Extract text from PDF
    #pdf_reader = PyPDF2.PdfReader()
    #extracted_text = " ".join([page.extract_text() for page in pdf_reader.pages if page.extract_text()])
    with open('./context/context.txt', "rb") as file:
        # Read the contents of the file
        extracted_text = file.read().decode('utf-8')
        print(f"Extracted Text: {extracted_text}")  # Debugging
    if not extracted_text:
        return jsonify({"status": "error", "message": "No text available. Upload a PDF first."}), 400

    if not extracted_text.strip():
        return jsonify({"status": "error", "message": "Could not extract text"}), 400

    return jsonify({"status": "success", "message": "PDF uploaded successfully", "text": extracted_text})


@app.route("/ask-question/", methods=["POST"])
def ask_question():
    global extracted_text

    print(f"Received Request: {request.json}") 
    
    if not extracted_text:
        return jsonify({"status": "error", "message": "No text available. Upload a PDF first."}), 400

    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"status": "error", "message": "No question provided"}), 400

    # Tokenize input
    try:
        
        inputs = tokenizer(question, extracted_text, return_tensors="pt", truncation=True,max_length=512,padding='max_length')

        # Run through the model
        with torch.no_grad():
            outputs = model(**inputs)

        answer_start = torch.argmax(outputs.start_logits)
        answer_end = torch.argmax(outputs.end_logits) + 1
        answer = tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(inputs.input_ids[0][answer_start:answer_end]))

        return jsonify({"status": "success", "answer": answer})
    except Exception as e:
        print(f"Error: {e}")  # Debugging
        return jsonify({"status": "error", "message": "Failed to process question"}), 500
        

if __name__ == "__main__":
    app.run(debug=True)
