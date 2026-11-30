from fastapi import FastAPI

app = FastAPI(title="AI & Data Lab API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ai-data-lab-api"}
