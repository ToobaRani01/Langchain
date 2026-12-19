from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

API = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

parser = JsonOutputParser()

template = PromptTemplate(
    template="""
    Give me a name , age and city of a frictional person  \n {format_instruction}""",

    input_variables=[],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)


chain = template | model | parser
result = chain.invoke({})
print(result)