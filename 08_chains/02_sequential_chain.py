import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser



load_dotenv()

API = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

prompt1 = PromptTemplate(
    template="""

   Explain the {topic} in detail and provide 3 examples of it.
    """,
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="""
    Summarize the following text in 5 points: \n {text}
    """,
    input_variables=["text"]
)


str_parser = StrOutputParser()

chain = prompt1 | model | str_parser | prompt2 | model | str_parser

result =  chain.invoke({"topic": "Artificial Intelligence"})

print("Result : \n ", result)

chain.get_graph().print_ascii()