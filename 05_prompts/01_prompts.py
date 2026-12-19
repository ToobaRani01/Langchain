
## Without prompt or static prompt where take input from user 

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os 
import streamlit as st

def user_query_func(user_input : str)-> str:

    load_dotenv()
    API = os.getenv("GEMINI_API_KEY")

    model = ChatGoogleGenerativeAI(
        model = "models/gemini-2.5-flash" ,
        api_key = API,
        temperature = 0.1
    )
    response = model.invoke(user_input)
    return response.content

# UI 
st.header("Reasearch Tool")

user_input = st.text_input("Enter Your Prompt : ")

if st.button("Submit"):
    st.text("Processing your request ...")
    response =user_query_func(user_input)
    st.write("### Response:")
    st.write(response)
   






