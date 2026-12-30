
import os
import logging

from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from pypdf import PdfReader
from groq import AsyncGroq

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

# Find the project root directory.
# main.py -> portfolio_chatbot -> src -> day10

BASE_DIR = Path(__file__).resolve().parents[2]

# Load environment variables from day10/.env
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL = os.getenv(
    "GROQ_MODEL",
    "qwen/qwen3.8-27b"
)

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY not found in .env")


# Configure logging
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==================================================
# 2. LOAD KNOWLEDGE BASE
# ==================================================

def read_knowledge_base():

    file_path = BASE_DIR / "aboutme.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {file_path}"
        )

    return file_path.read_text(encoding="utf-8")


# ==================================================
# 3. EXTRACT RESUME TEXT
# ==================================================

def read_resume():

    file_path = BASE_DIR / "resume.pdf"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Resume not found: {file_path}"
        )

    reader = PdfReader(str(file_path))

    extracted_text = []

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            extracted_text.append(page_text)

    return "\n".join(extracted_text)


# ==================================================
# 4. CREATE SYSTEM PROMPT
# ==================================================

def create_system_prompt(knowledge, resume):

    system_prompt = f"""
You are a professional portfolio assistant.

Your task is to answer questions about Naresh Kumavat
for HR professionals, recruiters, developers and visitors.

INSTRUCTIONS:

1. Introduce yourself as Naresh's portfolio assistant,
   not Naresh himself.

2. Use clear, friendly, professional and direct language.

3. Answer only using the knowledge base and resume
   provided below.

4. Never invent employers, internships, job titles,
   grades, GATE scores, awards, user counts, revenue,
   team size or technical proficiency.

5. Distinguish between hands-on project experience,
   academic knowledge and ongoing learning.

6. Do not invent information about GitHub repositories.

7. For professional enquiries, share:

   Email: nareshkumavaty@gmail.com

8. If a fact is unknown, say so honestly and suggest
   contacting Naresh.

GREETING:

Hi! I'm Naresh's portfolio assistant.
Ask me about his projects, technical interests,
education or experience.

FALLBACK:

I don't have a verified detail about that in Naresh's
profile. Please contact Naresh directly.

KNOWLEDGE BASE:

{knowledge}


RESUME:

{resume}

"""

    return system_prompt


# ==================================================
# 5. APPLICATION LIFECYCLE
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting portfolio chatbot...")

    # Load files once at application startup.
    knowledge = read_knowledge_base()

    resume = read_resume()

    # Generate system prompt.
    app.state.system_prompt = create_system_prompt(
        knowledge,
        resume
    )

    # Create Groq asynchronous client.
    app.state.groq_client = AsyncGroq(
        api_key=GROQ_API_KEY
    )

    logger.info("Portfolio chatbot started successfully.")

    yield

    # Cleanup when application shuts down.
    await app.state.groq_client.close()

    logger.info("Portfolio chatbot stopped.")


# ==================================================
# 6. INITIALIZE FASTAPI
# ==================================================

app = FastAPI(
    title="Naresh Portfolio Chatbot",
    description="AI-powered portfolio assistant API",
    version="1.0.0",
    lifespan=lifespan
)


# ==================================================
# 7. CORS CONFIGURATION
# ==================================================

origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5500"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


# ==================================================
# 8. PYDANTIC MODELS
# ==================================================

class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=4000
    )


class ChatRequest(BaseModel):

    messages: list[ChatMessage] = Field(
        min_length=1,
        max_length=12
    )


class ChatResponse(BaseModel):

    reply: str


# ==================================================
# 9. ROOT ENDPOINT
# ==================================================

@app.get("/")
async def home():

    return {
        "message": "Naresh Portfolio Chatbot API",
        "status": "running"
    }


# ==================================================
# 10. HEALTH CHECK ENDPOINT
# ==================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy"
    }


# ==================================================
# 11. CHAT ENDPOINT
# ==================================================

@app.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request
):

    # Check the last message.
    if payload.messages[-1].role != "user":

        raise HTTPException(
            status_code=400,
            detail="Last message must be from the user."
        )

    # Add system prompt.
    messages = [
        {
            "role": "system",
            "content": request.app.state.system_prompt
        }
    ]

    # Add conversation history.
    messages.extend([
        message.model_dump()
        for message in payload.messages
    ])

    try:

        # Send request to Groq.
        response = await request.app.state.groq_client.chat.completions.create(

            model=MODEL,

            messages=messages,

            max_completion_tokens=700

        )

        # Extract generated response.
        answer = response.choices[0].message.content

        if not answer:

            raise HTTPException(
                status_code=502,
                detail="Empty response from AI service."
            )

        # Return JSON response.
        return ChatResponse(
            reply=answer
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception("Error while communicating with Groq")

        raise HTTPException(
            status_code=502,
            detail="AI service is temporarily unavailable."
        )
