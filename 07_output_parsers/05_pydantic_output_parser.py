from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, EmailStr



load_dotenv()
API = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

class Person(BaseModel):
    name: str = Field(..., description="The name of the person")
    age: int = Field(..., description="The age of the person")
    email: EmailStr = Field(..., description="The email address of the person")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="""
    Give me the name, age and email of a {details} \n {format_instruction}
    """,
    input_variables=["details"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({"details": "person"})
print(result["name"])