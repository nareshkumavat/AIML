import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse 
from pathlib import Path
from pypdf import PdfReader
from groq import Groq
from dotenv import load_dotenv
import docx 
from pydantic import BaseModel
import json

load_dotenv()
myapi= os.getenv("GROQ_API_KEY")
if not myapi:
    raise ValueError("APi kaha h?")
client= Groq(api_key=myapi)

model = "qwen/qwen3.8-27b"


#SCHEMA -----------------------------------------------------------------------------------------
class Experience(BaseModel):
    company: str |None =None
    role: str |None=None
    duration: int |None=None
    description: str |None=None
    skillsUsed: list[str] =[]


class Resume(BaseModel):

    name: str|None=None
    email: str|None=None
    phone: int|str |None=None

    totalExperience: float|None=None
    skills: list[str] = []
    education:  list[Experience] =[]
    projects: list[str]=[]
    certifications: list[str]=[]


resumeSchema= Resume.model_json_schema()


class ChatRequest(BaseModel):
    question:str

def askCandidate(question:  str,resume: Resume):

    sysPrompt = f"""
        You are an AI assistant representing candidate.
        Your task is to answer the question based on following details:
        {resume.model_dump_json(indent=2)}
        
        Rules :
        1. Answer only using the instructions
        2. Never Hallucinate
        3. If information is not sufficient/not available say, "I don't have enough information to answer this."
        4. Be professional
        5. Answer as if HR is interviwing this candidate
        6. Be Honest

    """
    response = client.chat.completions.create(

        model=model,
        messages= [
            {
                "role":"system",
                "content": sysPrompt
            },
            {
                "role": "user",
                "content": question
            }

            
        ],stream=True
    )

    
    for chunk in response:
        if chunk.choices:
            content= chunk.choices[0].delta.content
            if content :
                print(content,end="",flush=True)
                yield content



#PDF EXTRACTION --------------------------------------------------------------------------------------
def readPDF(filepath:Path):
    reader = PdfReader(filepath)
    text= ""
    for page in reader.pages:
        pageText =page.extract_text()
        if pageText:
            text+= pageText+ "\n"

    return text

#PDF PARSING -------------------------------------------------------------------------
def parseResume(resume_text):
    system_prompt = f"""
        You are an expert resume parser.
    
        Extract information from the resume based on its meaning,
        not only based on exact section headings.
    
        Different resumes may use different headings.
    
        For example:
        - Experience
        - Professional Experience
        - Work History
        - Employment
        - Internships
    
        These may all contain relevant experience.
    
        Skills may also appear in the skills section, work experience,
        internships or projects.
    
        Return ONLY valid JSON matching this schema:
    
        {resumeSchema}
    
        Important rules:
    
        1. Do not invent information.
        2. If a value is not available, return null.
        3. If a list has no information, return an empty list.
        4. Include internships inside experiences.
        5. Extract skills mentioned across the entire resume.
        """
    user_prompt = f"""
        Parse the following resume:
    
        {resume_text}
        """
    message_system={
            "role" : "system",
            "content" : system_prompt
        }
    message_user={
            "role" : "user",
            "content" : user_prompt
        }
    messages=[message_system, message_user]
    response_format={
            "type": "json_object"
        }
    response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)
    raw_output = response.choices[0].message.content
    data = json.loads(raw_output)
    resume = Resume(**data)
    return resume

app = FastAPI()
@app.get("/")

def home():

    resumeText = readPDF(Path("resume.pdf"))
    resume= parseResume(resumeText)
    print(resume.model_dump_json(indent=2))
    return {
        "message":"resume parsedd"
    }

@app.post("/chat")

def chat(request: ChatRequest):
    resumeText = readPDF(Path("resume.pdf"))
    resume= parseResume(resumeText)
    answer= askCandidate(request.question, resume)
    return StreamingResponse(
        askCandidate(request.question, resume),
        media_type="text/plain"
    )
