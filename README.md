# AI & Data Lab — semester project

- [Korean defense script](DEFENSE_SCRIPT_KO.md)

Integrated Streamlit and FastAPI application for Titanic analysis, US baby-name EDA, image classification, object detection, Gemini comment replies, and document Q&A.

## Project structure

```text
app.py                         Streamlit entry point
Dockerfile                     Streamlit container image
Dockerfile.api                 Lightweight FastAPI container image
docker-compose.yml             Local two-service launch
render.yaml                    Render API deployment blueprint
requirements.txt               Full Streamlit application dependencies
requirements-api.txt           FastAPI service dependencies
requirements-dev.txt           FastAPI and acceptance-test dependencies
backend/
  main.py                      FastAPI routes and background comment processing
  schemas.py                   Pydantic request and settings schemas
  storage.py                   SQLite persistence and status history
  services/
    comment_agent.py           LangChain agent, Gemini-compatible ChatOpenAI, FAQ tool
    gemini.py                  Gemini text generation and embeddings for RAG
    ml.py                       Titanic EDA, cross-validation, and model search
    vision.py                   ResNet-18 and YOLOv8 Nano inference
    rag.py                      PDF/TXT extraction, chunking, embedding, retrieval
frontend/pages/
  ai_tools.py                  Comment dashboard, webhook simulator, settings, RAG
  ml.py                        Titanic and baby-name analysis views
  vision.py                    CNN and YOLO upload views
  home.py                      Project overview
tests/
  test_webhook_api.py          Webhook, duplicate, settings, failure, and tool checks
  test_ml_feature_groups.py    Engineered-feature group checks
  test_yolo_filter_params.py   YOLO confidence and NMS option checks
```

## Technologies

- Python, FastAPI, Pydantic, Streamlit, requests, SQLite
- LangChain `1.x`, `langchain-classic` `1.x` for the required `AgentExecutor` API, `langchain-core` `1.x`, and `langchain-openai` `1.x`
- Gemini API through Google's OpenAI-compatible Chat Completions endpoint for the comment agent and RAG answers; `google-genai` for RAG embeddings
- scikit-learn, XGBoost, PyTorch/torchvision, Ultralytics YOLOv8 Nano

The Gemini API key is used as the `ChatOpenAI` key with `base_url=https://generativelanguage.googleapis.com/v1beta/openai/`. This keeps the assignment's Gemini requirement and its supplementary `ChatOpenAI`/LangChain agent requirement on the same provider.

## Local run

1. Use Python 3.12 and install dependencies: `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and replace the Gemini API key placeholder. The sample also connects the Streamlit app to FastAPI at `http://localhost:8000`.
3. Start FastAPI in one terminal: `uvicorn backend.main:app --reload --port 8000`.
4. Start Streamlit in a second terminal: `streamlit run app.py`.
5. Open the app at `http://localhost:8501`; FastAPI health and API documentation are at `http://localhost:8000/health` and `http://localhost:8000/docs`.

The default SQLite database is `data/comments.db`. `DATABASE_PATH` can point to a different location. FastAPI creates the database and tables when the service starts.

## Docker run

First, copy `.env.example` to `.env` and set `GEMINI_API_KEY`.

### Build from source

```bash
docker compose up --build
```

### Run prebuilt images from the GitHub Release

1. Download [the Docker image archive](https://github.com/jenyabydaev-web/Term-Project/releases/download/docker-images-2026-12-07/term-project-docker-images.tar) into the repository root.
2. Load the images: `docker load -i term-project-docker-images.tar`.
3. Start the containers without rebuilding: `docker compose -f docker-compose.release.yml up --no-build`.

The release Compose file uses the image tags included in the archive. The `.env` file is still required for `GEMINI_API_KEY` and is not included in the archive.

Open Streamlit at `http://localhost:8501` and FastAPI at `http://localhost:8000/docs`.

Docker Compose stores SQLite data in the `api_data` named volume. Stop the services with `docker compose -f docker-compose.release.yml down` when using the prebuilt images, or `docker compose down` when building from source.

## Automated checks

Install the development test tools and run the backend checks:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The backend tests use a temporary SQLite file and mocked Gemini responses, so they do not need a real API key or make paid model calls. The development requirements install only the backend and test dependencies. GitHub Actions runs the same checks for pushes and pull requests.

## Demo assets and test walkthrough

Ready-to-upload examples for the Streamlit demo and a short Russian runbook are in [docs/DEMO_GUIDE_RU.md](docs/DEMO_GUIDE_RU.md). The demo image, RAG text, webhook JSON, and tests that validate those assets are under `demo_assets/` and `tests/test_demo_assets.py`. GitHub Actions runs the checks on pushes and pull requests; the runbook explains how to show the latest green result and the separate live model demos.

## Comment webhook and API

`POST /webhook/comment` accepts a comment event. Required fields are `comment_id`, `post_id`, `author`, and `content`; `platform` is optional, while `tone` and `extra_context` can also be supplied. Invalid or missing fields receive FastAPI's 422 response. The endpoint stores the event and responds with HTTP 202. When automatic generation is enabled, the background worker changes the status from `pending` to `processing`, then to `completed` or `failed`.

Example request:

```json
{
  "comment_id": "cmt-1001",
  "post_id": "post-213",
  "platform": "Instagram",
  "author": "user_01",
  "content": "Можно подробнее рассказать об этом?",
  "tone": "Дружелюбный",
  "extra_context": ""
}
```

Available routes:

- `POST /webhook/comment` — receive a comment and queue reply generation
- `GET /api/comments?limit=200` — list comments, reply history, and status counts
- `GET /api/comments/{comment_id}` — view one comment and its processing details
- `GET /api/settings` and `PATCH /api/settings` — read or update auto-reply and default tone
- `GET /health` — service health

Submitting an existing `comment_id` returns the stored event and does not generate a second reply. If auto-reply is disabled, the event is kept as `pending` and Gemini is not called. The generated reply is a draft: the app does not publish to social networks.

The LangChain agent uses `ChatOpenAI`, `create_tool_calling_agent`, and `AgentExecutor`. Its custom `lookup_reply_guidance` tool checks built-in safe-response guidance about pricing, returns, delivery, and general questions. The result is included in the model context; the comment is treated as untrusted text. Transient Gemini capacity errors can trigger a fallback to another configured Gemini model.

## Streamlit and deployment

### Public deployments

- Streamlit application: https://term-project-tfmehl4uqjyrynukvabynq.streamlit.app
- FastAPI API: https://term-project-api-oregon.onrender.com
- API health check: https://term-project-api-oregon.onrender.com/health

The active API is a Docker web service in Render's Oregon region. It was created separately because Google Gemini rejected requests from the previous service's outbound address with a location eligibility error. The Oregon service has been confirmed live and successfully processed a webhook comment.

### Recreate the current Render API deployment

Create a new **Web Service** from this repository and configure:

- Branch: `main`
- Runtime: Docker
- Region: Oregon
- Root Directory: leave blank
- Docker Build Context Directory: `.`
- Dockerfile Path: `./Dockerfile.api`
- Health Check Path: `/health`
- Free instance
- Environment variables: `GEMINI_API_KEY` (secret) and `DATABASE_PATH=/tmp/comments.db`

The current `render.yaml` Blueprint still specifies the old Singapore region. Use the manual Web Service settings above when recreating the currently working Oregon deployment. Render does not allow changing the region of an existing service, so create a new service for another region.

### Connect Streamlit to FastAPI

In Streamlit Cloud, open **Manage app → Settings → Secrets** and set:

```toml
FASTAPI_BASE_URL = "https://term-project-api-oregon.onrender.com"
GEMINI_API_KEY = "your-key"
```

The API key is also required in the Render service environment. Never commit API keys or `.env`. The free Render service can sleep when idle and uses temporary storage, so its SQLite comment history may reset after it sleeps, restarts, or is replaced.

## Data analysis and AI modules

- Machine Learning: Titanic EDA, ten classifiers compared with stratified 5-fold metrics, out-of-fold diagnostics, an interactive confusion matrix, feature-importance display, and XGBoost tuning. The model-selection view also includes a 5-outer/3-inner nested cross-validation estimate and a fixed-model feature ablation for family, cabin, and fare-per-person groups. Nested validation estimates selection among the ten standard candidates; the separate XGBoost hyperparameter search is not nested. US baby-name EDA comes from annual files in the book's repository.
- CNN: pretrained ImageNet ResNet-18 inference on an uploaded image, with top predictions and confidence.
- YOLO: pretrained YOLOv8 Nano inference with adjustable confidence and IoU thresholds, optional class-agnostic non-maximum suppression for overlapping labels, an annotated image, class/confidence/bounding-box table, and downloadable CSV results.
- RAG: upload text-based PDF or UTF-8 TXT files, split into overlapping chunks, create Gemini embeddings through LangChain's embedding interface, retrieve with LangChain `InMemoryVectorStore`, and answer from those passages with source references. The vector index is held in the Streamlit session; scanned PDFs need OCR.
- Titanic files: `train.csv` is the training set. `genderclassmodel.csv` is a baseline prediction file for `test.csv`, not hidden ground truth. Any comparison to it should be described as prediction agreement, not as test accuracy.

## Manual acceptance checklist

1. Send a valid event in the webhook simulator; confirm the 202 response and that the comment appears in the dashboard.
2. Send the same `comment_id` again; confirm it is marked as duplicate and is not generated twice.
3. Send a request with a required field missing from `/docs`; confirm a 4xx response.
4. Turn auto-reply off in System Settings and send another event; confirm it stays `pending`.
5. Turn auto-reply on and send a fresh event; confirm the final status and reply appear in history. If Gemini fails, confirm the event is `failed` with an error summary.
6. Change the default tone and reload `/api/settings`; confirm the saved value is returned by FastAPI.

The repository also includes automated checks for valid and invalid webhook input, status changes, duplicate IDs, disabled auto-reply, provider failure, settings use, and custom-tool registration/context.

The Streamlit Cloud app entry point is `app.py`. The instructor's CNN/YOLO notebook and Titanic example script are reference materials; production code is organized under `backend/services` and `frontend/pages`.
