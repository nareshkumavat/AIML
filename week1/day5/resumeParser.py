import os
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document


load_dotenv()

myapikey= os.getenv("GROQ_API_KEY")

if not myapikey:
    raise ValueError("API not found")

client= Groq(api_key= myapikey)

model="qwen/qwen3.8-27b"
role= "user"


#first create job description which will be compared against resume to see match.

jobDesc = """
About the role
We are hiring Data Analyst College Interns to learn analytics on the job while completing their studies. You will get structured training and work on real business reports from week one.
The program is designed for current college students from any stream who are comfortable with numbers and want to jumpstart a career in data analytics.
Key responsibilities
Learn SQL, Excel, and Power BI through guided training
Clean and organise data for reports
Build simple dashboards and weekly reports
Track KPIs and flag unusual numbers
Support senior analysts with ad-hoc analysis
Write basic SQL queries with guidance
Document report logic and data sources
Present findings to your mentor every week
Required skills and qualifications
Currently pursuing a degree (B.Tech, B.Sc, B.Com, BBA, BCA, MBA, or equivalent)
Good Excel skills (pivot tables, VLOOKUP)
Comfort with numbers and basic statistics
Good communication
Attention to detail
Preferred skills (good to have)
SQL or Python basics
Analytics course certificate
What you will gain
Hands-on training and real business problems while you study
Potential conversion to a full-time Data Analyst role upon graduation based on performance
Practical training in SQL, Excel, and Power BI
A dedicated mentor
Who should apply
Current college students from any stream looking for data analytics internships that provide real-world experience and can lead to full-time roles after graduation.
Quick tips for the rest of the form on this page:
Job type: Consider switching from Full time to Internship.
Seniority: Change from Entry level to Intern.
Education needed: Update from Graduate to 12th pass or Any qualification (since they haven't graduated yet).
Pay: You may want to switch Pay is per from A year (CTC in lakhs) to A month (₹) for an internship stipend.
"""
class jobD(BaseModel):
    role:str
    requiredSkills: list[str]
    preferredSkills:list[str]
    minimumExperience:float | None
    educationRequirements: list[str]
    responsibilities:list[str]

jobSchema = jobD.model_json_schema()


systemPrompt= f"""
You are an expert HR assistant.

Your job is to analyze job descriptions and extract
structured information from them.

Return ONLY valid JSON matching this schema:

{jobSchema}
IMPORTANT:
Do NOT return the schema itself.
Do NOT return fields like "properties", "title" or "type".
Fill the schema with actual information extracted from the job description.

If minimum experience is not mentioned, return null.
If information for a list is missing, return an empty list.
Do not invent information.
"""

userPrompt = f"""
Analyze the following job description:

{jobDesc}
"""


messageSystem= {
    "role": "system",
    "content": systemPrompt

}

message = {
    "role": "user",
    "content": userPrompt
}

response_format={
    "type" : "json_object"
}

messages = [ messageSystem, message]

response= client.chat.completions.create( model=model, messages=messages, response_format=response_format)

answer= response.choices[0].message.content


#converting to JSON

import json
rawJson = answer
jobData = json.loads(rawJson)
job= jobD(**jobData)

print(job.minimumExperience)
print(job.educationRequirements)


#Now we will define Resume Schema

class MatchResult(BaseModel):
    score:float
    details:dict

class Experience(BaseModel):
    company: str |None =None
    role: str |None=None
    duration: int |None=None
    description: str |None=None
    skillsUsed: list[str] =[]


class Resume(BaseModel):

    name: str|None=None
    email: str|None=None
    phone: int|None=None

    totalExperience: float|None=None
    skills: list[str] = []
    education:  list[Experience] =[]
    projects: list[str]=[]
    certifications: list[str]=[]


resumeSchema= Resume.model_json_schema()

def finalScore(job, resume): # json output- job
    matchSchema= MatchResult.model_json_schema()

    prompt=  f"""
    You are an HR recruiter.

    Compare the candidate's resume with the job description.

    JOB DESCRIPTION:
    {job.model_dump_json(indent=2)} 

    CANDIDATE RESUME:
    {resume.model_dump_json(indent=2)}
    Return JSON matching this schema:

    {matchSchema}

    Give me:

    1. Candidate name
    2. Matching skills
    3. Missing important skills
    4. Whether experience requirement is met
    5. Overall match percentage from 0 to 100
    6. A short final verdict

    Keep the response concise and easy to read.
    """


    message={
        "role": "user",
        "content" : prompt
    }
    messages=[message]
    response_format={
        "type": "json_object"
    }
    response = client.chat.completions.create(model=model, messages=messages, response_format=response_format)
    data = json.loads(response.choices[0].message.content)
    return MatchResult(**data)

def parse_resume(resume_text):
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



def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text



def read_docx(file_path):
    document = Document(file_path)
    text = ""
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"
    
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + "\n"
    return text


def read_resume(file_path):
    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)
    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)
    else:
        return None



# lets do it now
resume_folder = Path("resumes")
all_results=[]
for file_path in resume_folder.iterdir():
    #C:\Users\Pratyush\padho_with_pratyush\week1\day5\resumes\abhay resume new - Abhay Singh.pdf
    if file_path.suffix.lower() not in [".pdf", ".docx"]:
        continue
    print("\nProcessing:", file_path.name)
    resume_text = read_resume(file_path)
    parsed_resume=parse_resume(resume_text) # llm call1
    time.sleep(5)
    result = finalScore(job, parsed_resume) #llm caLL2
    #score and details
    #acount chtgpt
    # request bhejna shhur krega millions
    #chattgot server jam ho jayega
    time.sleep(5)
    print("Score:", result.score)
    all_results.append({
        "name": parsed_resume.name,
        "score": result.score,
        "details": result.details
    })
all_results.sort(
    key=lambda candidate: candidate["score"],
    reverse=True
)
top_2 = all_results[:2]
worst_2 = all_results[-2:]


print("TOP 2 CANDIDATES")
for candidate in top_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print(candidate["details"])

print("LOWEST 2 CANDIDATES")
for candidate in worst_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )
    print(candidate["details"])