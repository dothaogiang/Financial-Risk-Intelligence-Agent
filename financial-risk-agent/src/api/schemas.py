from pydantic import BaseModel
from typing import Optional

class QuestionRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"

class AnalysisResponse(BaseModel):
    answer: str
    session_id: str 