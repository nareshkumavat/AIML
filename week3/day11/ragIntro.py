import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
myapi = os.getenv("GROQ_API_KEY")
if not myapi :
    raise ValueError("API not found")

client = Groq(api_key= myapi)

model = "qwen/qwen3.8-27b"

#STEP 1 
knowledgeBase = {
    "age": "Naresh is 21 years old",
    "occupation": "Naresh is student",
    "net worth": "Naresh's net worth is 1000. "
}

#STEP 2 - Retrival
def retrival(question):
    question= question.lower()
    if "age" in question:
        return knowledgeBase["age"]
    elif "occupation" in question:
        return knowledgeBase["occupation"]
    else:
        return knowledgeBase["net worth"]
    
def ask_llm(question):

    context = retrival(question)
    systemPrompt= f"""
    
    You are chat assistant.
    Your task is to answer user's questions/queries.
    You should answer based on this Knowledge Base. {context}.
    Do not hallucinate. 
    Answer in one line only.

    """
    sysMessage= {
        "role": "system",
        "content": systemPrompt
    }
    message = {
    "role":"user"
    ,"content":question
    }

    messages= [sysMessage, message]

    response = client.chat.completions.create( model= model, messages= messages)
    answer= response.choices[0].message.content
    return answer


question = " what is Naresh's age?"
print(ask_llm(question))

question1 = " how old is naresh?"
print(ask_llm(question1))

#Meaning of both question is same, yet our model is unable to understand the question. It is due to rigid structure of retrival software. This was the first stage of RAG and later it is was improved to overcome these issues that makes it rigid and it is impossible for developers to write multiple if else in retrival software to fulfuill all these conditions. 


    









