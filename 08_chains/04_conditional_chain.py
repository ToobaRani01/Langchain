from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch , RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv
import os

load_dotenv()

API = os.getenv("GEMINI_API_KEY")


model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

str_parser = StrOutputParser()

class ClassificationResult(BaseModel):
     sentiment: Literal["positive" , "negative"] = Field(..., description="The overall sentiment of the review")

parser2 = PydanticOutputParser(pydantic_object=ClassificationResult)
     
prompt1 = PromptTemplate(
    template="""
    Classify the following input text into one of the following categories: "positive" or "negative".
    \n Input text: {text} \n {format_instruction}

    """ ,
    input_variables=["text"] ,
    partial_variables={"format_instruction": parser2.get_format_instructions()}
)


prompt2 = PromptTemplate(
    template="""
    write an appropriate response of this positive feedback in 2 sentence : {text}
    """ , 
    input_variables=["text"] )



prompt3 = PromptTemplate(
    template="""
    write an appropriate response of this negative feedback in 2 sentence : {text}
    """ , 
    input_variables=["text"] )



classification_chain = prompt1 | model | parser2

positive_response_chain = prompt2 | model | str_parser
negative_response_chain = prompt3 | model | str_parser


branch_chain = RunnableBranch(
     (lambda x:x.sentiment == "positive" , positive_response_chain) ,
     (lambda x:x.sentiment ==  "negative" , negative_response_chain) ,
     RunnableLambda(lambda x: "Invalid sentiment classification")
)

final_chain = classification_chain | branch_chain
result = final_chain.invoke({"text": "this is terrible phone bad experience."})

print(result)

final_chain.get_graph().print_ascii()