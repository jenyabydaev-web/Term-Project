import streamlit as st

from frontend.pages.home import render as render_home
from frontend.pages.ml import render as render_ml
from frontend.pages.vision import render_cnn, render_yolo

st.set_page_config(page_title="AI & Data Lab", page_icon="🧪", layout="wide")

PAGES = {
    "Home": render_home,
    "Machine Learning": render_ml,
    "CNN image classification": render_cnn,
    "YOLO object detection": render_yolo,
    "Gemini comment assistant": None,
    "Document Q&A (RAG)": None,
}

st.sidebar.title("AI & Data Lab")
page_name = st.sidebar.radio("Project modules", list(PAGES))
renderer = PAGES[page_name]
if renderer:
    renderer()
else:
    st.title(page_name)
    st.info("This module is planned and will be added after the core app is connected.")


