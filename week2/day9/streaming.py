import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()   

myapikey= os.getenv("GROQ_API_KEY")
if not myapikey :
    raise ValueError("Api key not found")

client= Groq(api_key = myapikey)
model = "qwen/qwen3.8-27b"

prompt= "Explain how Internet works "

message = {

    "role": "user" ,
    "content": prompt
}

messages = [message]

# response = client.chat.completions.create(model= model, messages=messages)
# answer= response.choices[0].message.content
# print(answer)


stream = client.chat.completions.create(model= model, messages=messages,stream=True)

for chunk in stream:
    content= chunk.choices[0].delta.content
    if content:
        print(content, end="",flush=True)