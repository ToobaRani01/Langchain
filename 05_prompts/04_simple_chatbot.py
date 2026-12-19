from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv




load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash",
        api_key = GEMINI_API_KEY ,
        temperature = 0.1
    )

chat_history = []

while True:
    user_input = input("User : ")
    chat_history.append(f"User : {user_input}")
    if user_input.lower() == "exit":
        break
    response = model.invoke(chat_history)
    chat_history.append(f"AI : {response.content}")
    print("Ai : ", response.content)




print(chat_history)