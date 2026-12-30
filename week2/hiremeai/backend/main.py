import json
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is missing")
client = Groq(api_key=api_key)

MODEL = "qwen/qwen3.8-27b"
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"


# SCHEMA ----------------------------------------------------------------
class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None        # e.g. "3 months" or "2023 - 2027"
    description: str | None = None
    skillsUsed: list[str] = []


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    totalExperience: float | None = None
    skills: list[str] = []
    education: list[Experience] = []
    projects: list[str] = []
    certifications: list[str] = []


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)  # protects your API quota


# PDF -------------------------------------------------------------------
def read_pdf(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


# Runs once, then the result is reused for every question
@lru_cache(maxsize=1)
def resume_context() -> str:
    text = read_pdf(BASE_DIR / "resume.pdf")
    system = f"""You are an expert resume parser. Extract information by meaning,
not only by section headings. Return ONLY valid JSON matching this schema:
{json.dumps(Resume.model_json_schema())}
Do not invent information. Use null or an empty list when something is missing.
"projects" must be a list of strings: project name plus a short description."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": text}],
            response_format={"type": "json_object"},
            reasoning_effort="none",
        )
        resume = Resume(**json.loads(response.choices[0].message.content))
        return resume.model_dump_json(indent=2, exclude={"phone"})
    except Exception as error:  # if parsing fails, use the plain resume text
        print(f"Resume parsing failed: {error}")
        resume_context.cache_clear()
        return text


# CHAT ------------------------------------------------------------------
def ask_candidate(question: str):
    about_me = (BASE_DIR / "aboutme.txt").read_text(encoding="utf-8")
    system = f"""You are an AI assistant representing Naresh Kumavat in an HR interview.

RESUME:
{resume_context()}

MORE ABOUT NARESH:
{about_me}

Rules:
1. Answer only from the information above. Never make things up.
2. If it isn't there, say "I don't have enough information to answer this."
3. Be professional, honest and brief.
4. Do not share his phone number."""
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": question}],
            reasoning_effort="none",
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as error:
        print(f"Chat failed: {error}")
        yield "Sorry, I can't answer right now. Please try again in a minute."


# APP -------------------------------------------------------------------
app = FastAPI()


@app.post("/chat")
def chat(request: ChatRequest):
    return StreamingResponse(ask_candidate(request.question), media_type="text/plain")


# Must stay LAST: serves frontend/index.html at "/"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")