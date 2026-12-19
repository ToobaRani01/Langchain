from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
API = os.getenv("GEMINI_API_KEY")


template = PromptTemplate(
    template="""

    Generate 3 facts about the {topic}  
    """ ,
    input_variables=["topic"]
)

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)


parser = StrOutputParser()


chain = template | model | parser

result = chain.invoke({"topic": "AI"})
print("Result : \n ", result)


# for visualize the chain 

chain.get_graph().print_ascii()