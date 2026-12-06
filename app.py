import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from frontend.pages.home import render as render_home
from frontend.pages.ml import render as render_ml
from frontend.pages.vision import render_cnn, render_yolo
from frontend.pages.ai_tools import render_comment_assistant, render_document_qa

st.set_page_config(page_title="AI & Data Lab", page_icon="🧪", layout="wide")

PAGES = {
    "Home": render_home,
    "Machine Learning": render_ml,
    "CNN image classification": render_cnn,
    "YOLO object detection": render_yolo,
    "Gemini comment assistant": render_comment_assistant,
    "Document Q&A (RAG)": render_document_qa,
}

st.sidebar.title("AI & Data Lab")
page_name = st.sidebar.radio("Project modules", list(PAGES))
renderer = PAGES[page_name]
renderer()

