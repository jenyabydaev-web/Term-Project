# AI & Data Lab

Starter project for the semester web application. The first implemented feature is a Titanic EDA page and a baseline comparison of five scikit-learn classifiers.

## Local run

Install dependencies with `pip install -r requirements.txt`, then start the Streamlit interface with `streamlit run app.py`.

Start the FastAPI service separately with `uvicorn backend.main:app --reload --port 8000`. Its health endpoint is `/health`.

The app reads Titanic `train.csv` from `data/` when present, otherwise it loads the public raw CSV from the course repository. It also displays `genderclassmodel.csv` as a baseline forecast. That file does not contain the hidden test-set ground truth.

## Deployment

The Streamlit entry point is `app.py`. Connect this repository in Streamlit Community Cloud and select that file as the app entry point. FastAPI will need a separate deployment target; its URL can be configured when the webhook module is implemented.
