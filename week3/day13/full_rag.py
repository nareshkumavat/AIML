import os
from dotenv import load_dotenv
from groq import Groq
from pathlib import Path

from sentence_transformers import SentenceTransformer
import numpy as np


load_dotenv()
myapi = os.getenv("GROQ_API_KEY")
if not myapi :
    raise ValueError("API not found")

client = Groq(api_key=myapi)

groqModel = "qwen/qwen3.8-27b"
model = SentenceTransformer("all-MiniLM-L6-v2")

def cosine_similarity(a,b): #finds the similarity between two  text in vector
    return np.dot(a,b)/(np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(qembeddings):
    scores = []
    for i, document in enumerate(embeddings):
        score= cosine_similarity(qembeddings,document)
        scores.append(score,document[i])

    scores.sort(reverse=True)
    return scores[0]
    

#for knowledge base we have made these documents
documents=[
    "Employees recieve 24 days of paid leave per year",

    "Employee work from  the office on Tuesday, Wednesday, and Thursday",

    "Monday and Friday are optional work-from-home days",

    "Employees  recieve Rs. 3000 per month for gym reibursment",

    "Employees can claim Rs. 2000 per month for home internet",
    

    "Employee have 90 day notice period"
]

embeddings = model.encode(documents)

#It will compare the query and document embeddings to retrieve the data

def retrieveData(qembeddings):
    scores = []
    for i, document in enumerate(embeddings):
        score= cosine_similarity(qembeddings,document)
        scores.append((score,documents[i]))

    scores.sort(reverse=True)
    return scores[0]


def askLLM(query,context):
    systemPrompt = f"""
    Answer in one line only.
    make sure you don't hallucinate.
    context= {context}
    """
    sysMessage= {
        "role": "system",
        "content":systemPrompt
    }

    userMessage= {
        "role":"user",
        "content": query
    }

    messages= [ sysMessage, userMessage]
    response= client.chat.completions.create(model= groqModel, messages=messages)
    answer = response.choices[0].message.content
    return answer

query = "I will get free wifi?"
qembeddings = model.encode(query)
score,context= retrieveData(qembeddings)
print("Similarity Score:", score)
print("Retrieved Context:", context)

answer = askLLM(query,context)
print(answer)
