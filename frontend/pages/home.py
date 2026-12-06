import streamlit as st


def render() -> None:
    st.title("AI · Data Analysis Integrated Application")
    st.write("A semester project bringing data analysis and AI demonstrations into one web app.")

    st.subheader("Project modules")
    cards = [
        ("Machine Learning", "Titanic EDA, model comparison, and prediction"),
        ("CNN", "Image classification with pretrained ResNet-18"),
        ("YOLO", "Object detection with YOLOv8 Nano"),
        ("Gemini", "Comment webhook and AI-generated replies"),
        ("RAG", "Document upload, vector search, and grounded answers"),
    ]
    columns = st.columns(3)
    for index, (name, description) in enumerate(cards):
        with columns[index % len(columns)]:
            st.markdown(f"**{name}**")
            st.caption(description)

    st.info(
        "All five module pages are included. Gemini features need an API key; the webhook dashboard, "
        "comment history, and settings also need the FastAPI service URL."
    )

