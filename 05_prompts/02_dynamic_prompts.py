


### with dynamic prompt 

from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
import os
import streamlit as st
from langchain_core.prompts import PromptTemplate



# Define a function to create and invoke a dynamic prompt based on user input variables
def dynamic_prompt(paper_title, style_input, lenth_input):

    # laod environment variables from .env file
    load_dotenv()
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
    # Initialize the Google Generative AI model with the API key and desired parameters
    model = GoogleGenerativeAI(
        model = "gemini-2.5-flash",
        api_key = GEMINI_API_KEY ,
        temperature = 0.1
    )
    # Define a dynamic prompt template with placeholders for user input variables
    user_PromptTemplate = PromptTemplate(
        template=""""

        Please Summarize the Reasearch paper titled '{paper_title}' with the follwing Specifications:
        Explaination Style: {style_input}
        Explaination Length: {lenth_input}
        
        1. Mathematical Details:
            - Include mathematical equations, formulas, and derivations relevant to the research paper.
            - Explain the mathematical concepts in a clear and simple , intuitive code snipped where need.
            - Provide step-by-step explanations of the mathematical concepts and their applications in the context of the 
        
        2. Analogy:
            - Use analogies to explain complex concepts in a more relatable and understandable way.
            - If certain information is not available in the research paper, respond with "Information not available in the research paper."
            - Create analogies that connect the research paper's concepts to everyday experiences or familiar ideas.
            - Ensure that the analogies are accurate and effectively convey the intended meaning.
            - Ensure the summary is clear , accurate, and concise, providing a comprehensive overview of the research paper while adhering to the specified style and length requirements.

        """,
        input_variables = ["paper_title", "style_input", "lenth_input"],
        validate_template=True
    )


    
    # fill the dynamic prompt template with user input variables to create a complete prompt
    prompt = user_PromptTemplate.invoke({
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