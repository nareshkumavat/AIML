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
prompt = "how are you?"

message={
    "role": role,
    "content":prompt
}

messages= [message]
response = client.chat.completions.create(model=model, messages=messages, max_tokens=100)

#usage
usage=response.usage
print("\nPrompt Tokens:", usage.prompt_tokens)
print("\nCompletion Tokens:", usage.completion_tokens)
print("\nFinish Reason:", response.choices[0].finish_reason)


print( response.choices[0].message.content)