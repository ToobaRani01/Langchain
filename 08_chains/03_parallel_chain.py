import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


load_dotenv()

API = os.getenv("GEMINI_API_KEY")

model1 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

model2 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

model3 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=API,
    temperature=0.1
)

prompt1 = PromptTemplate(
    template="""
Generate short and simple notes about the {topic}.
""",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="""
Make 10 quiz questions about the topic {topic}.
""",
    input_variables=["topic"]
)

final_prompt = PromptTemplate(
    template="""
Merge the following notes and quiz questions into a single
well-organized educational document.

NOTES:
{notes}

QUIZ QUESTIONS:
{quiz_questions}

Create the final document with:

1. Topic
2. Notes
3. Quiz Questions
""",
    input_variables=["notes", "quiz_questions"]
)

parser = StrOutputParser()


notes_chain = prompt1 | model1 | parser
quiz_chain = prompt2 | model2 | parser

parallel_chain = RunnableParallel({
    "notes": notes_chain,
    "quiz_questions": quiz_chain
})

merge_chain = (parallel_chain| final_prompt| model3| parser)

result = merge_chain.invoke({
    "topic": "Python programming"
})

print("Result:\n")
print(result)

merge_chain.get_graph().print_ascii()