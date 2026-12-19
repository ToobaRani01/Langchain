from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

API = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)


template1 = PromptTemplate(
    template="Define the {topic} in detail in term of technical",

    variable_names=["topic"],
)

template2 = PromptTemplate(
    template="make 5 line summary about {txt} ",

    variable_names=["txt"],
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser 

result = chain.invoke({"topic": "AI"})
print("Result : \n ", result)
