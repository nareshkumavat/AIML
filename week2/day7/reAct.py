import os
from groq import Groq
from pathlib import Path
from time import sleep
from dotenv import load_dotenv

load_dotenv()

myapikey= os.getenv("GROQ_API_KEY")

if not myapikey:
    raise ValueError("API Key not found")

client= Groq(api_key=myapikey)
model="qwen/qwen3.8-27b"

#toool
def get_weather(place):
    if place == "MUMBAI":
        return "Sunny"
    elif place == "Navi Mumbai":
        return "Cloudy"

    else:
        return 0

def predictWeather(currentWeather):

    if currentWeather == "Sunny":
        return "Sunny"
    elif currentWeather == "Cloudy":
        return "Might Rain"
    else :
        return "Unpredicatable"


tools= {
    "Get_Weather": get_weather, 
    "Predict_Weather": predictWeather
}

systemPrompt = """

#Role
You are a Weather reporter. 
#Task

You have these tools:
 
get_weather(place)
predictWeather(currentWeather)

IMPORTANT:
call tools exactly like these examples:

Action: get_weather("Mumbai")
Action: predictWeather("Sunny")

never write:
get_weather(place = "Mumbai")
predictWeather(currentWeather= "Sunny")

Follow these rules:
1. Decide what you need to do next.
2. Call only one tool at a time
3. After writing  an action, stop immeditately
4. Never guess the output or invent a tool
5. Wait until you recieve an Observation
6. Then decide your next action.
7. When the task is complete , give the Final Answer


Format:

Thought: what you need to do
Action: tool_name(argument)


when finished:
Final Answer: your answer

"""


