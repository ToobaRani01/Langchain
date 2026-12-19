from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv




load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash",
        api_key = GEMINI_API_KEY ,
        temperature = 0.1
    )



messages = [
    SystemMessage(content="You are a helpful assistant provide me details breifly ."),
    HumanMessage(content="What is the difference between supervised and unsupervised learning?")]


response = model.invoke(messages)

Ai_message = AIMessage(content=response.content)
messages.append(Ai_message)


print("Chat History:")
print("System : ", messages[0].content)
print("User : ", messages[1].content)
print("AI : ", messages[2].content)
