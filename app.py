# Note
# fastapi handles the /check endpoint the extension calls
# gradio gives us a simple ui so anyone can test it in the browser

# cors needed so the browser extension can actually reach this api
# loads once when the server starts, reused for every request

# returns just what the extension needs - flagged or not, score, and which word triggered it

# gradio ui mounted at root so the space has something visible

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from hybrid_scorer import HybridScorer

app = FastAPI(title="BoliKawach", description="Offensive Nepali text detection API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

scorer = HybridScorer()   # loads model + lexicon once at startup, reused every request

class CommentRequest(BaseModel):
    text: str

class CommentResponse(BaseModel):
    flagged: bool
    max_score: int
    trigger: str | None

@app.post("/check", response_model=CommentResponse)
def check_comment(req: CommentRequest):
    result = scorer.score_comment(req.text)
    return CommentResponse(
        flagged=result["flagged"],
        max_score=result["max_score"],
        trigger=result["trigger"],
    )

@app.get("/health")
def health():
    return {"status": "ok", "model": "bolikawach-v1"}
