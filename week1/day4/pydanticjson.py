import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq   

load_dotenv()

myapikey= os.getenv("GROQ_API_KEY")

if not myapikey:
    raise ValueError("API Key not found.")

client= Groq(api_key= myapikey)

model= "qwen/qwen3.8-27b"
role= "user"


#for Structured output:
from pydantic import BaseModel
class Ticket(BaseModel):
    Name:str
    Email:str
    PhoneNo: int
    Issue: str

schema = Ticket.model_json_schema()

responseFormat= {
    "type": "json_object"
    
}

systemPrompt= f'''
You are a customer support agent who extract information from customer ticket and follow this JSON format strictly {schema}
'''
messageSystem = {
    "role": "system", 
    "content": systemPrompt
}

text= "Hello my name is naresh. I bought an digital camera from your store in Navi Mumbai. When i went home it stopped working and is completely useless. my email is abc@gmail.com please contact me and replace this camera. my number is 8239333333"
prompt = f'''
This is a customer ticket and i want you extract customer details from this {text}
'''

message={
    "role": role,
    "content":prompt
}

messages= [messageSystem, message]
response = client.chat.completions.create(model=model, messages=messages, response_format=responseFormat)

# #usage
# usage=response.usage
# print("\nPrompt Tokens:", usage.prompt_tokens)
# print("\nCompletion Tokens:", usage.completion_tokens)
# print("\nFinish Reason:", response.choices[0].finish_reason)


answer= response.choices[0].message.content



#now we need to store this in form or JSON
import json
rawJson= answer
dataFile = json.loads(rawJson)
ticket = Ticket(**dataFile)

print(ticket.Name)
print(ticket.Email)
print(ticket.PhoneNo)
print(ticket.Issue )