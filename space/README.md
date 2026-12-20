---
title: MediBERT QA API
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# MediBERT QA API (Hugging Face Space)

Lightweight Docker API hosting your fine-tuned ClinicalBERT / BioBERT extractive QA model on a free Hugging Face CPU Space.

## Setup

1. Create a new Space on Hugging Face with **SDK: Docker** (Public, CPU basic - free).
2. Upload the contents of this `space/` folder (`Dockerfile`, `requirements.txt`, `app.py`, `README.md`).
3. *(Optional)* In **Space Settings → Variables and secrets**:
   - `MODEL_ID`: defaults to `jon-t/Bio_ClinicalBERT_QA`. Replace with your own HF model repo once trained (e.g. `adhu1010/clinicalbert-qa-final`).
   - `SPACE_API_KEY`: optional secret token required as `Authorization: Bearer <SPACE_API_KEY>`.
4. In **Vercel Project Settings → Environment Variables**, set:
   - `QA_API_URL`: `https://<your-username>-<your-space-name>.hf.space`
   - `SPACE_API_KEY`: *(only if you set it on the Space)*
5. Redeploy on Vercel.

## Endpoints

- `GET /` — health check (`{"status": "ok", "model": "..."}`)
- `POST /ask` — body: `{"question": "...", "context": "..."}` → `{"status": "success", "answer": "..."}`
