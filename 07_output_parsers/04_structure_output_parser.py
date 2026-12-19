from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StructuredOutputParser , ResponseSchema


load_dotenv()
API = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
    
)
schemas = [
    ResponseSchema(name="Fact_1", description="A fact nuber 1 about the person"),
    ResponseSchema(name="Fact_2", description="A fact number 2 about the person"),
    ResponseSchema(name="Fact_3", description="A fact number 3 about the person")
]
parser = StructuredOutputParser.from_response_schemas(schemas)

template = PromptTemplate(
    template="""
    Give 3 facts about a {topic}  \n {format_instruction}
    """,
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({"topic": "Python programming"})
print(result)