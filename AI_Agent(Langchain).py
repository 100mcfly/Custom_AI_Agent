from mailbox import Message

from dotenv import load_dotenv
import os

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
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

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user", "{input}")]
)

chain = prompt | llm | StrOutputParser()

print("Albert: Hi, I'm Albert. How can i help you today?")

history = []

while True:
    user_prompt = input("You: ")
    if user_prompt == "exit":
        break
    response = chain.invoke({"input": user_prompt, "history": history})
    print("Albert:", response)
    history.append(HumanMessage(content=user_prompt))
    history.append(AIMessage(content=response))
