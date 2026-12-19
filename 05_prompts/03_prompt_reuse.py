


### with dynamic prompt 

from langchain_google_genai import ChatGoogleGenerativeAI
import os
import streamlit as st
from langchain_core.prompts import PromptTemplate , load_prompt



# Define a function to create and invoke a dynamic prompt based on user input variables
def dynamic_prompt(paper_title, style_input, lenth_input):

    # laod environment variables from .env file
    load_dotenv()
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
    # Initialize the Google Generative AI model with the API key and desired parameters
    model = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash",
        api_key = GEMINI_API_KEY ,
        temperature = 0.1
    )
    # using reusable prompts
    user_prompt = load_prompt("prompt.json")

    
    # fill the dynamic prompt template with user input variables to create a complete prompt
    prompt = user_prompt.invoke({
        "paper_title": paper_title,
        "style_input": style_input,
        "lenth_input": lenth_input
    })
    # Generate a response from the model using the dynamic prompt
    response = model.invoke(prompt)

    return response


st.header("Reasearch Assistant")
paper_title = st.selectbox("Select a paper title:", ["AI in Healthcare", "Climate Change Impacts", 
                                                     "Blockchain for Security", "Deep Learning Applications",
                                                       "Renewable Energy Solutions"])

style_input = st.selectbox("Select a style:", ["Formal", "Informal", "Technical", "Code oriented", "Mathematical"])

lenth_input = st.selectbox("Select a response length:", ["Short(1-2 Paragraph)", "Medium (3-5 Paragraph)", "Long(Detail Explanation)"])





if st.button("Summarize"):
    response = dynamic_prompt(paper_title, style_input, lenth_input)
    st.write(response)