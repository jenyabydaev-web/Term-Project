# AI & Data Lab

Semester web application with Titanic model comparison, US baby-name EDA, ResNet-18 classification, YOLOv8 Nano detection, a Gemini comment-reply assistant, and document Q&A (RAG).

## Local run

Install dependencies with `pip install -r requirements.txt`, then start the Streamlit interface with `streamlit run app.py`.

Start the FastAPI service separately with `uvicorn backend.main:app --reload --port 8000`. Its health endpoint is `/health`.

## Run with Docker

Copy `.env.example` to `.env`, add your Gemini API key, then run `docker compose up --build`. Open Streamlit at `http://localhost:8501` and the FastAPI docs at `http://localhost:8000/docs`. The Streamlit comment assistant calls the FastAPI webhook when `FASTAPI_BASE_URL` is configured; otherwise it calls Gemini directly. Stop both services with `Ctrl+C`.

The app loads Titanic `train.csv` from the project `data/` folder when present, otherwise it reads the public raw CSV from the course data repository. It also shows the `genderclassmodel.csv` baseline forecast; that file is a prediction file, not the hidden ground truth for `test.csv`.

## Deployment

The Streamlit entry point is `app.py`. Connect this repository in Streamlit Community Cloud and select that file as the app entry point. Add `GEMINI_API_KEY = "your-key"` under Manage app → Settings → Secrets. Never commit the key.

The Gemini comment assistant generates a draft and does not publish replies. RAG supports text-based PDF and UTF-8 TXT files; embeddings and the vector index live in the current Streamlit session. Scanned PDFs need OCR before upload. FastAPI also provides `POST /webhook/comment`, which returns a generated reply draft. For a split cloud deployment, set `FASTAPI_BASE_URL` in Streamlit Cloud Secrets and `GEMINI_API_KEY` on the API service. Set `GEMINI_API_KEY` in Streamlit Cloud Secrets too if RAG or direct Gemini fallback is needed. Never commit keys.

