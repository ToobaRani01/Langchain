from pydantic import BaseModel , Field , EmailStr
from typing import TypedDict , Annotated , Optional , Literal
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

# ceate json schema for structured output
json_schema = {
    "title": "Review",
    "description": "Schema about product review",
    "type": "object",
    "properties": {
        "product_name": {
            "type": "string",
            "description": "The name of the product being reviewed"
        },
        "key_themes": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "The key themes or topics discussed in the review"
        },
        "summary": {
            "type": "string",
            "description": "A brief summary of the review"
        },
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative"],
            "description": "The overall sentiment of the review"
        },
        "prons": {
            "type": ["array","null"],
            "items": {
                "type": "string"
            },
            "description": "The positive aspects of the product mentioned in the review add in the list"
        },
        "cons": {
            "type": ["array","null"],
            "items": {
                "type": "string"
            },
            "description": "The negative aspects of the product mentioned in the review add in the list"
        }
    },
    "required": [
        "product_name",
        "key_themes",
        "summary",
        "sentiment"
    ]
}



structure_model = model.with_structured_output(json_schema)    

response = structure_model.invoke(""" It’s an okay laptop, but there are some drawbacks. Performance can slow down with multiple applications open, and the speakers aren’t very impressive. It’s usable, but I expected more.""")

print(response)





