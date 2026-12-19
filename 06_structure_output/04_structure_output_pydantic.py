from pydantic import BaseModel , Field , EmailStr
from typing import Optional , Literal
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import json
from dotenv import load_dotenv


load_dotenv()


Api_key = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    api_key = Api_key,
    temperature = 0.1
    )

# ceate schema for structured output
class Review(BaseModel):
    product_name :str = Field(..., description="The name of the product being reviewed") 
    key_themes : Optional[list[str]] = Field(None , description= "The key themes or topics discussed in the review")
    summary: str = Field(...,description= "A brief summary of the review")
    sentiment: Literal["positive" , "negative"] = Field(..., description="The overall sentiment of the review")
    prons : Optional[list[str]] = Field(None, description="The positive aspects of the product mentioned in the review add in the list")  
    cons : Optional[list[str]] = Field(None, description= "The negative aspects of the product mentioned in the review add in the list") 

structure_model = model.with_structured_output(Review)    

response = structure_model.invoke(""" It’s an okay laptop, but there are some drawbacks. Performance can slow down with multiple applications open, and the speakers aren’t very impressive. It’s usable, but I expected more.""")
print(response)
dict_response = response.model_dump()
print(dict_response["sentiment"])



with open("review.json" , "w") as file:
    json.dump(dict_response, file, indent=4)




