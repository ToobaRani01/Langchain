from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv



load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


model = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash",
        api_key = GEMINI_API_KEY , 
        temperature = 0.1
    )



chat_tempelate = ChatPromptTemplate([
    ("system", "You are a helpful {domain} expert."),
    ("human", "Please explain the  {topic} in detail with real world application .")
])

prompt = chat_tempelate.invoke({
    "domain": "machine learning",
    "topic": "difference between supervised and unsupervised learning"
})


print("Prompt : ", prompt)   