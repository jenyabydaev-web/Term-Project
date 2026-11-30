# AI & Data Lab

Starter project for the semester web application. Working modules include Titanic EDA and model comparison, US baby-name EDA, pretrained ResNet-18 image classification, and YOLOv8 Nano object detection.

## Local run

Install dependencies with `pip install -r requirements.txt`, then start the Streamlit interface with `streamlit run app.py`.

Start the FastAPI service separately with `uvicorn backend.main:app --reload --port 8000`. Its health endpoint is `/health`.

The app loads Titanic `train.csv` from the project `data/` folder when present, otherwise it reads the public raw CSV from the course data repository. It also shows the `genderclassmodel.csv` baseline forecast; that file is a prediction file, not the hidden ground truth for `test.csv`.

## Deployment

The Streamlit entry point is `app.py`. Connect this repository in Streamlit Community Cloud and select that file as the app entry point. The FastAPI service will need a separate deployment target; its URL can be added to the Streamlit app when the webhook feature is implemented.


