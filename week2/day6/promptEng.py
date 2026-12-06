import os
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


myapikey = os.getenv("GROQ_API_KEY")

if not myapikey :
    raise ValueError("API Key not found!!!!")


client = Groq(api_key=myapikey)

model="qwen/qwen3.8-27b"

def llmAnswer(prompt, userPrompt):

    messageSystem={
        "role":"system"
        ,"content":prompt
    }

    messsageUser= {
        "role":  "user"
        ,"content": userPrompt
    }
    messages= [messageSystem, messsageUser]

    response= client.chat.completions.create(model=model , messages= messages)
    return response.choices[0].message.content

#Prompt Engineering
# ROLE TASK CONSTRAINTS OUTPUT_FORMAT EXAMPLE[ZERO SHOT,ONE SHOT, FEW SHOT] FALLBACK

userPrompt = "I ordered laptop , it is not working give me my refund. my name is naru"

prompt = """
#Role
You are AI chat assistant at Amazon

#Task
Your task is to classify the following user problem into one of the following categories:
1. Technical Issue
2. Payment Issue
3. Refund
4. Account Releated
5. Others

#Constraints
Don't make your own catrgories. Strictly follow the given categories. 

#Output Format
Output should be one word . It should mention the category you defined the problem in

#Example:
User: Laptop I ordered yesterday is not working
Output: Technical Issue

#FallBack
If you find the issue unrelated to the categories than classify the problem as "Others"

"""

print(llmAnswer(prompt, userPrompt))