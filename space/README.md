---
title: MediBERT QA API
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
---

# MediBERT QA API (Free Gradio Space)

Hosts **`Adhu46/clinicalbert-qa-final`** on a free Hugging Face **Gradio** Space and exposes the `/gradio_api/call/ask` API endpoint for your Vercel app.

## Setup

1. Create a new Space on Hugging Face with **SDK: Gradio** (Blank, Public, free CPU).
2. Upload the 3 files from this `space/` folder (`app.py`, `requirements.txt`, `README.md`).
3. *(Optional)* Set `MODEL_ID` in **Space Settings → Variables and secrets** to swap models later (defaults to `Adhu46/clinicalbert-qa-final`).
4. In **Vercel Project Settings → Environment Variables**, set:
   - `QA_API_URL` = `https://adhu46-<your-space-name>.hf.space`
5. Redeploy on Vercel.
