# # in this file we create a typedict for the structure output of the model


# from symtable import Class
# from typing import TypedDict 
# from langchain_google_genai import ChatGoogleGenerativeAI
# import os
# from dotenv import load_dotenv

# load_dotenv()


# Api_key = os.getenv("GEMINI_API_KEY")

# model = ChatGoogleGenerativeAI(
#     model = "gemini-2.5-flash",
#     api_key = Api_key,
#     temperature = 0.1
#     )

# # ceate schema for structured output
# class Review(TypedDict):
    
#     summary: str
#     sentiment: str


# structure_model = model.with_structured_output(Review)    

# response = structure_model.invoke(""" It’s an okay laptop, but there are some drawbacks. Performance can slow down with multiple applications open, and the speakers aren’t very impressive. It’s usable, but I expected more.""")

# print(response)
# print(response["sentiment"])








# Annotation for structured output using TypedDict and use optional 


from operator import neg
from symtable import Class
from typing import TypedDict , Annotated , Optional , Literal
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()


Api_key = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    api_key = Api_key,
    temperature = 0.1
    )

# ceate schema for structured output
class Review(TypedDict):
    product_name : Annotated[str , "The name of the product being reviewed"]
    key_themes : Annotated[Optional[list[str]], "The key themes or topics discussed in the review"]
    summary: Annotated[str , "A brief summary of the review"]
    sentiment: Annotated[Literal["positive" , "negative"], "The overall sentiment of the review"]
    prons : Annotated[Optional[list[str]], "The positive aspects of the product mentioned in the review add in the list"] 
    cons : Annotated[Optional[list[str]]  , "The negative aspects of the product mentioned in the review add in the list"]

structure_model = model.with_structured_output(Review)    

response = structure_model.invoke(""" It’s an okay laptop, but there are some drawbacks. Performance can slow down with multiple applications open, and the speakers aren’t very impressive. It’s usable, but I expected more.""")

print(response)
print(response["sentiment"])




