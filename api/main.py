import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


def load_services():
    # Imported here so tests can run without models or API keys
    from transformers import pipeline
    from src.agent import FinancialResearchAgent
    from src.rag_pipeline import FinancialRAGPipeline

    rag = FinancialRAGPipeline(os.getenv("CHROMA_DIR", "./chroma_db"))
    rag.load_existing()
    sentiment = pipeline("text-classification",
                         model=os.getenv("SENTIMENT_MODEL", "ProsusAI/finbert"))
    return FinancialResearchAgent(rag=rag), sentiment


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent, app.state.sentiment = load_services()
    yield


app = FastAPI(title="Financial Research API", lifespan=lifespan)


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Query, request: Request):
    return request.app.state.agent.run(q.text)


@app.post("/sentiment")
def sentiment(q: Query, request: Request):
    return request.app.state.sentiment(q.text, truncation=True)[0]
