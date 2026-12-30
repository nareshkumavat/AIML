import os
from groq import Groq
from dotenv import load_dotenv
from pathlib import Path
from time import sleep 


load_dotenv()

myapikey= os.getenv("GROQ_API_KEY")
if not myapikey :
    raise ValueError("api not found")


client = Groq(api_key= myapikey)
model= "qwen/qwen3.8-27b"

#prompt chaining 

JD="""
We are hiring a Backend Python Developer.

Requirements:
- Strong Python
- FastAPI or Django
- PostgreSQL
- Docker
- AWS
- REST APIs
- 2+ years of experience

"""

RESUME="""
Name: Rahul Sharma

Experience:
3 years as a Software Developer.

Skills:
Python, FastAPI, MySQL, Docker,
REST APIs, Git

Projects:
Built a food delivery backend using
FastAPI and MySQL.

Deployed applications using Docker.
"""

def askLLM(userPrompt , systemPrompt):

    userMessage = {
        "role": "user",
        "content": userPrompt
    }

    systemMessage = {
        "role": "system",
        "content": systemPrompt
    }

    messages= [ systemMessage, userMessage]

    response = client.chat.completions.create(model=model , messages=messages)

    answer= response.choices[0].message.content

    return answer

def step1_resumeExt():

    systemPrompt= """
    ROLE:
    You are a professional HR assistant. 
    
    TASK:
    Your task is to extract skills  from candidate resume data provided.

    RULES
    1. Only return the skills no other information.
    2. Do not invent any skills by your self
    3. keep skills comma separated
    """

    userPrompt=f"""

    Extract the skills from this resume {RESUME}
    """
    return askLLM(systemPrompt,userPrompt)

def step2_JDExt():

    systemPrompt= """
    ROLE:
    You are a professional HR assistant. 
    
    TASK:
    Your task is to extract skills  from candidate Job Description data provided.

    RULES
    1. Only return the skills no other information.
    2. Do not invent any skills by your self
    3. keep skills comma separated
    """

    userPrompt=f"""

    Extract the skills from this resume {JD}
    """
    return askLLM(systemPrompt,userPrompt)

def step3_compare(resume, jd):

    systemPrompt= """
        ROLE:
        You are a professional HR assistant. 
        
        TASK:
        Your task is to compare skills of Job Description and Resume. Based on Comparition generate a scroe out of 100 .

        This score will be used to know which candidate is sutiable as per Job Description.
    
        RULES
        1. Use the skills given data  for comparision 
        2. Do not invent any skills by your self. 
        
        """
    
    userPrompt=f"""
        Match the skills and generate skills. 

        Job description: {jd}
        and Resume: {resume}
        
        """
    return askLLM(systemPrompt,userPrompt)


candidate= step1_resumeExt()
print(candidate)
sleep(2)
jd= step2_JDExt()
print(jd)
sleep(2)
score= step3_compare(candidate,jd)

print(score)