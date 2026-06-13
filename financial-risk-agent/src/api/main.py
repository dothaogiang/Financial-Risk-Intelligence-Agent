import os
import json
import uuid
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from src.api.schemas import QuestionRequest, AnalysisResponse
from src.agent.graph import run_agent
from src.reports.generator import generate_pdf

app = FastAPI(
    title="Financial Risk Intelligence API",
    description="AI Agent phân tích rủi ro tài chính",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service"  : "Financial Risk Intelligence Agent",
        "version"  : "1.0.0",
        "status"   : "running",
        "endpoints": ["/analyze", "/report", "/health", "/docs"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(request: QuestionRequest):
    try:
        session_id = request.session_id or str(uuid.uuid4())
        answer     = run_agent(request.question, session_id=session_id)
        return AnalysisResponse(answer=answer, session_id=session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ReportRequest(QuestionRequest):
    credit_data  : dict | None = None
    fraud_data   : dict | None = None
    sentiment_data: dict | None = None


@app.post("/report")
def generate_report(request: ReportRequest):
    try:
        session_id = request.session_id or str(uuid.uuid4())
        pdf_path   = generate_pdf(
            session_id       = session_id,
            credit_result    = request.credit_data,
            fraud_result     = request.fraud_data,
            sentiment_result = request.sentiment_data,
        )
        return FileResponse(
            path             = pdf_path,
            media_type       = "application/pdf",
            filename         = f"risk_report_{session_id}.pdf",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
