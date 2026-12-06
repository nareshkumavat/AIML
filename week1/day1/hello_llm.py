import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
myapikey= os.getenv("GROQ_API_KEY") #accessing API Keys

if not myapikey:  #if not found show error
    raise ValueError("API Error!")
client = Groq(api_key= myapikey)

model="qwen/qwen3.8-27b"
role="user" 
prompt="How are you? what is LLM?" #Actual question that is needed to ask.

message={
    "role":role,
    "content": prompt

}
messages=[message]
response= client.chat.completions.create( model=model, messages=messages)

print(response)

print("#########################################################")

print(response.choices[0].message.content)

