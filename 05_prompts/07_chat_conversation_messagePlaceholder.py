from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
import os
from dotenv import load_dotenv


load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash", 
        api_key = GEMINI_API_KEY ,
        temperature = 0.1
    )


prompt_template = ChatPromptTemplate([
    ("system", "You are a helpful customer support agent ."),
    # for conversation message placeholder we can use {topic} as a placeholder for user input
    MessagesPlaceholder(variable_name="chat_history"),
    ("human" , "{user_query}")
])


chat_history = []
# load chat history file it can be file or db containing previous conversation history

with open("..\\05_prompts\\07_chat_history.txt") as file:
    chat_history.extend(file.readlines())


print("Chat History : ", chat_history)



prompt = prompt_template.invoke({
    "chat_history": chat_history,
    "user_query": "how many days are there to recieve my order ?"
})


model_response = model.invoke(prompt)

print("Model Response : ", model_response.content)
