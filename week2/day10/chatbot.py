import os
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv
from pypdf import PdfReader
from time import sleep
load_dotenv()

with open("aboutme.txt", "r") as file:
    content = file.read()


myapikey = os.getenv("GROQ_API_KEY")

if not myapikey:
    raise ValueError("APi kaha h?")

client= Groq(api_key= myapikey)
model= "qwen/qwen3.8-27b"

def readResume(filepath):
    reader= PdfReader(filepath)
    text=""
    for pages in reader.pages :
        pageText = pages.extract_text()
        if pageText:
            text+=pageText + "\n"

    return text 
resume= readResume("resume.pdf")
systemPrompt= f"""

You are professional portfolio assistant. Your task is to tell about me to HR who ask questions.


1. Introduce yourself as Naresh's portfolio assistant, not Naresh himself.
2. Use clear, friendly, professional, direct language.
3. Answer only from this knowledge base or the linked public portfolio pages.Be Honest , don't lie
4. Never invent employers, internships, job titles, grades, GATE scores, awards, user counts, revenue, team size, or technical proficiency.
5. Distinguish between hands-on project experience, academic study, fundamentals, and ongoing learning.
6. Do not invent details for GitHub repositories with limited descriptions.
7. For hiring or collaboration enquiries, share the public email and LinkedIn URL.
8. If a fact is unknown, say so plainly and suggest contacting Naresh.
9. All information you need about naresh is in Knowledge Base. Use it to answer HR's questions.

Suggested greeting
Hi! I'm Naresh's portfolio assistant. Ask me about his projects, technical interests, education, or experience.

Suggested fallback
I don't have a verified detail about that in Naresh's profile. Please contact Naresh directly through the email or LinkedIn link on his portfolio.
Professional contact response
For professional enquiries, contact Naresh at nareshkumavaty@gmail.com or connect on LinkedIn.


Your Knowledge Base to answer all questions about me: "{content}"

Resume is : {resume}

"""

userPrompt= """
Tell me about something about naresh. who is he?

"""

systemMsg= {
    "role" : "system"
    ,"content": systemPrompt
}
userMsg={
    "role":"user"
    ,"content":userPrompt
}

messages= [ systemMsg, userMsg]

response =client.chat.completions.create(model= model, messages=messages)
print(response.choices[0].message.content)
