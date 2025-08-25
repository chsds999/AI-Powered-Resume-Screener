from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from .model import ScreenerModel

app = FastAPI(title="AI Resume Screener")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = ScreenerModel()

class ScreenInput(BaseModel):
    resume_text: str
    job_text: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/api/screen")
def screen(inp: ScreenInput):
    res = model.screen(inp.resume_text, inp.job_text)
    return {
        "match_score": res.match_score,
        "missing_keywords": res.missing_keywords,
        "top_overlaps": res.top_overlaps,
        "suggested_bullets": res.suggested_bullets,
        "debug": res.debug
    }