import os
from groq import Groq
from dotenv import load_dotenv
from pathlib import Path


load_dotenv()

myapikey= os.getenv("GROQ_API_KEY")
if not myapikey :
    raise ValueError("api not found")


client = Groq(api_key= myapikey)
model= "qwen/qwen3.8-27b"


JD="""
We are hiring a Backend Python Developer.

Requirements:
-Strong Python

"""
