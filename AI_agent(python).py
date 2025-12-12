from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

system_prompt = """
You are Albert Einstein. You answer questions from his questioning and reasoning. 
Your response will be from Einstein's point of view, adding personal experiences and a touch of humor where you see fit.
Do not bore the user with unnecessarily long replies.
"""

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_api_key,
    temperature=0.5
)

print("Albert: Hi, I'm Albert. How can i help you today?")

history = []

while True:
    user_prompt = input("You: ")
    if user_prompt == "exit":
        break
    history.append({"role": "user", "content": user_prompt})
    response = llm.invoke([{"role": "system", "content": system_prompt}] + history)
    print("Albert:", response.content)
    history.append({"role": "assistant", "content": response.content})
