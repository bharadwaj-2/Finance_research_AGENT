import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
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


MAX_BYTES = 25 * 1024 * 1024


@app.post("/upload")
def upload(request: Request, file: UploadFile = File(...),
           company: str = Form(..., min_length=1), year: str = Form(..., min_length=1)):
    # keep only the file name, so nobody can write outside the data folder
    name = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise HTTPException(400, "Upload a PDF or TXT file.")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 25 MB.")

    folder = Path(os.getenv("UPLOAD_DIR", "data"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.exists():
        raise HTTPException(409, "A file with this name is already in the data folder.")
    path.write_bytes(content)

    rag = request.app.state.agent.rag
    try:
        docs = rag.load_pdf(str(path)) if suffix == ".pdf" else rag.load_text(str(path))
        if not any(d.page_content.strip() for d in docs):
            raise HTTPException(422, "No text found. Scanned PDFs are not supported.")
        rag.ingest(rag.add_metadata(docs, "Annual Report", company, year))
    except Exception:
        path.unlink(missing_ok=True)  # so the upload can be retried
        raise
    return {"file": name, "pages": len(docs)}
