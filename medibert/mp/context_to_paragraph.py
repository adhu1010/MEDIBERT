import os
import google.generativeai as genai
import re

def context_to_para():
    with open('context/final_context_output.txt','r') as f:
        text = f.read()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash') #or gemini-pro-vision, gemini-flash
    response = model.generate_content(f"Provide a detailed reference text with detailed sentence as paragraphs for these detail {text}. only the text needed no headings and other")

    with open('context.txt','w') as w:
        w.write(response.text)
context_to_para()

