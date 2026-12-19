from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Transformer pipeline
generator = pipeline(
    "text-generation",
    model="gpt2"
)

# Convert Transformer pipeline into LangChain LLM
llm = HuggingFacePipeline(
    pipeline=generator
)


template1 = PromptTemplate(
    template="Define the {topic} in detail in term of technical",

    variable_names=["topic"],
)

template2 = PromptTemplate(
    template="make 5 line summary about {txt} in term of technical",

    variable_names=["txt"],
)

parser = StrOutputParser()

chain = template1 | llm  | parser | template2 | llm | parser

response = chain.invoke({"topic": "AI"})

print("Result : \n ", response)