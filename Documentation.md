# LangChain Complete Learning Notes

These notes cover the workspace flow from Gemini setup through prompts, structured output, output parsers, chains, and a basic runnable example.

## 1. LangChain

LangChain is a framework for building applications around large language models (LLMs). It provides reusable components for prompts, chat messages, models, parsers, vector stores, retrievers, and workflows.

### Core building blocks

- **Model:** Sends input to an LLM and returns a response.
- **Prompt:** Controls what instruction is sent to the model.
- **Parser:** Converts model output into text, JSON, or a Python object.
- **Chain:** Connects components using the pipe operator (`|`).
- **Embedding:** Converts text into a numeric vector.
- **Retriever:** Finds relevant document chunks for a query.
- **Memory:** Stores previous conversation context.
- **Runnable:** A standard interface implemented by LangChain components.

## 2. Environment setup

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
Huggingtoken=your_huggingface_token
```

Install the required packages:

```bash
pip install python-dotenv langchain langchain-core langchain-google-genai
pip install langchain-classic langchain-community langchain-huggingface
pip install google-genai transformers torch scikit-learn faiss-cpu pypdf
```

Load environment variables:

```python
import os
from dotenv import load_dotenv

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
huggingface_token = os.getenv("Huggingtoken")

if not gemini_api_key:
    raise RuntimeError("GEMINI_API_KEY is not set")
```

Never hardcode API keys in notebooks or Python files.

---

# 01. Google Gemini API

## Check the LangChain version and Gemini models

```python
import os
import langchain
from dotenv import load_dotenv
from google.genai import Client

load_dotenv()

print("LangChain version:", langchain.__version__)

client = Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Available models:")
for model in client.models.list():
    print(model.name)
```

## Simple Gemini chat model

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.9,
    max_output_tokens=2000
)

response = model.invoke("What is the capital of Pakistan?")
print(response.content)
```

- `model` selects the Gemini model.
- `temperature` controls randomness.
- `max_output_tokens` limits the response size.
- `invoke()` sends input to the model.
- `response.content` contains the generated text.

## Gemini chat model with conversation memory

```python
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.9,
    max_output_tokens=5000
)

memory = ConversationBufferMemory()

conversation = ConversationChain(
    llm=llm,
    memory=memory
)

response = conversation.run(
    "What is the President of Pakistan? Include years of service."
)
print(response)
```

### Temperature

- `0.0`: More deterministic and factual.
- `0.1`–`0.3`: Stable for coding and summarization.
- `0.7`–`1.0`: More creative and varied.

---

# 02. Hugging Face API

Hugging Face models can be used locally through a Transformers pipeline or remotely through Hugging Face endpoints.

## Local text-generation pipeline

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="gpt2"
)

result = generator(
    "Briefly define AI in technical terms?",
    max_new_tokens=100
)

print(result[0]["generated_text"])
```

## Hugging Face endpoint in LangChain

```python
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-2-7b-chat-hf",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("Huggingtoken")
)

chat_model = ChatHuggingFace(llm=llm)

response = chat_model.invoke("Hello, how are you?")
print(response.content)
```

This example requires a valid Hugging Face token and access to the selected model. A `401 Unauthorized` response usually means the token is invalid or missing, or the model is not accessible.

## Hugging Face model through LangChain pipeline

```python
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="openai-community/gpt2",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.5,
        "max_new_tokens": 100
    }
)

chat_model = ChatHuggingFace(llm=llm)
response = chat_model.invoke("What is the capital of France?")
print(response)
```

## Hugging Face pipeline wrapper

```python
from transformers import pipeline
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

generator = pipeline(
    "text-generation",
    model="openai-community/gpt2",
    temperature=0.5,
    max_new_tokens=100
)

llm = HuggingFacePipeline(pipeline=generator)
chat_model = ChatHuggingFace(llm=llm)

response = chat_model.invoke("What is the capital of France?")
print(response)
```

---

# 03. Embedding models

An embedding is a vector of floating-point numbers that represents the meaning of text.

Important uses include:

- Document similarity
- Semantic search
- RAG retrieval
- Clustering
- Duplicate detection

## Create one embedding

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    dimensions=32
)

vector = embedding_model.embed_query("Tooba Rani")

print(vector)
print("Vector dimensions:", len(vector))
```

## Create document embeddings

```python
document = [
    "Tooba Rani",
    "Aisha",
    "Esha",
    "Yusra"
]

vectors = embedding_model.embed_documents(document)
print(vectors[0])
```

`embed_query()` is used for a user's search text. `embed_documents()` is used for documents or chunks that will be stored and searched.

---

# 04. Document similarity and RAG

## Cosine similarity

Cosine similarity measures how close two vectors are:

- **1:** Highly similar
- **0:** No similarity
- **-1:** Opposite direction

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    dimensions=756
)

documents = [
    "Machine Learning learns patterns from structured data.",
    "Deep Learning uses neural networks with many layers.",
    "Generative AI creates new text, images, or audio.",
    "ML models improve accuracy with more training data.",
    "DL requires GPUs for heavy computational processing."
]

query = "What is GenAI?"

document_vectors = embedding_model.embed_documents(documents)
query_vector = embedding_model.embed_query(query)

similarity_scores = cosine_similarity(
    [query_vector],
    document_vectors
)[0]

index, score = sorted(
    list(enumerate(similarity_scores)),
    key=lambda item: item[1]
)[-1]

print(query)
print(documents[index])
print("Similarity score:", score)
```

## RAG flow

RAG means **Retrieval-Augmented Generation**.

1. Load documents from PDF, database, website, or text.
2. Split documents into smaller chunks.
3. Convert chunks into embeddings.
4. Store vectors in a vector database.
5. Embed the user's query.
6. Retrieve the most relevant chunks.
7. Send the retrieved context and question to the LLM.
8. Generate an answer based on the context.

---

# 05. Prompts

## What is a prompt?

A prompt is the instruction or input given to an LLM. It tells the model what to do, how to format the answer, and what context or constraints to follow.

Important prompt components are:

- **Task:** What the model should do.
- **Context:** Background information.
- **Input:** Dynamic user data.
- **Constraints:** Length, style, format, and restrictions.
- **Example:** Optional reference showing the expected answer.

Good prompt structure:

```text
Role: You are a helpful [role].
Task: Perform [task].
Context: Use [context].
Input: [input].
Rules: Follow [rules].
Output: Return [format].
```

LangChain uses templates so that prompts can be reused and filled with dynamic variables.

## 05.1 Static prompt: `01_prompts.py`

This example accepts any prompt directly from a Streamlit text box.

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
import streamlit as st


def user_query_func(user_input: str) -> str:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    model = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        api_key=api_key,
        temperature=0.1
    )

    response = model.invoke(user_input)
    return response.content


st.header("Research Tool")

user_input = st.text_input("Enter Your Prompt:")

if st.button("Submit"):
    st.write("### Response:")
    st.write(user_query_func(user_input))
```

Use this when no fixed instruction format is required.

## 05.2 Dynamic prompt: `02_dynamic_prompts.py`

This example uses `PromptTemplate` to insert paper title, explanation style, and response length.

```python
from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import os
import streamlit as st


def dynamic_prompt(paper_title, style_input, length_input):
    load_dotenv()

    model = GoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.environ.get("GEMINI_API_KEY"),
        temperature=0.1
    )

    prompt_template = PromptTemplate(
        template="""
Summarize the research paper titled '{paper_title}'.

Explanation style: {style_input}
Explanation length: {length_input}

1. Mathematical Details:
   - Include relevant formulas and equations.
   - Explain concepts step by step.

2. Analogy:
   - Use clear real-world analogies.
   - If information is unavailable, say:
     "Information not available in the research paper."
""",
        input_variables=[
            "paper_title",
            "style_input",
            "length_input"
        ],
        validate_template=True
    )

    prompt = prompt_template.invoke({
        "paper_title": paper_title,
        "style_input": style_input,
        "length_input": length_input
    })

    return model.invoke(prompt)


st.header("Research Assistant")

paper_title = st.selectbox(
    "Select a paper title:",
    [
        "AI in Healthcare",
        "Climate Change Impacts",
        "Blockchain for Security",
        "Deep Learning Applications",
        "Renewable Energy Solutions"
    ]
)

style_input = st.selectbox(
    "Select a style:",
    ["Formal", "Informal", "Technical", "Code oriented", "Mathematical"]
)

length_input = st.selectbox(
    "Select a response length:",
    ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long"]
)

if st.button("Summarize"):
    st.write(dynamic_prompt(paper_title, style_input, length_input))
```

## 05.3 Save a prompt: `03_prompt_generator.py`

`PromptTemplate.save()` stores the template as JSON.

```python
from langchain_core.prompts import PromptTemplate

prompt_template = PromptTemplate(
    template="""
Please summarize the research paper titled '{paper_title}'.

Explanation style: {style_input}
Explanation length: {length_input}

Include relevant mathematical details and clear analogies.
""",
    input_variables=[
        "paper_title",
        "style_input",
        "length_input"
    ],
    validate_template=True
)

prompt_template.save("prompt.json")
print("Prompt saved successfully")
```

The result is stored in `05_prompts/prompt.json`.

## 05.4 Reuse a saved prompt: `03_prompt_reuse.py`

`load_prompt()` loads and fills a previously saved JSON prompt.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import load_prompt
import streamlit as st

load_dotenv()


def dynamic_prompt(paper_title, style_input, length_input):
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.1
    )

    prompt = load_prompt("prompt.json")

    final_prompt = prompt.invoke({
        "paper_title": paper_title,
        "style_input": style_input,
        "length_input": length_input
    })

    return model.invoke(final_prompt)


st.header("Research Assistant")

paper_title = st.selectbox(
    "Select a paper title:",
    ["AI in Healthcare", "Climate Change Impacts",
     "Blockchain for Security", "Deep Learning Applications",
     "Renewable Energy Solutions"]
)

style_input = st.selectbox(
    "Select a style:",
    ["Formal", "Informal", "Technical", "Code oriented", "Mathematical"]
)

length_input = st.selectbox(
    "Select a response length:",
    ["Short", "Medium", "Long"]
)

if st.button("Summarize"):
    st.write(dynamic_prompt(paper_title, style_input, length_input))
```

## 05.5 Terminal chat loop: `04_simple_chatbot.py`

This example manually stores every user and AI message in a list.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

chat_history = []

while True:
    user_input = input("User: ")

    if user_input.lower() == "exit":
        break

    chat_history.append(f"User: {user_input}")
    response = model.invoke(chat_history)
    chat_history.append(f"AI: {response.content}")

    print("AI:", response.content)
```

This is basic memory. Messages are kept only while the program is running.

## 05.6 Typed chat messages: `05_chat_messages_type.py`

LangChain provides specific message classes for role-based chat history.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

messages = [
    SystemMessage(
        content="You are a helpful assistant. Answer briefly."
    ),
    HumanMessage(
        content="What is the difference between supervised and unsupervised learning?"
    )
]

response = model.invoke(messages)

messages.append(AIMessage(content=response.content))

print(messages)
```

### Message roles

- `SystemMessage`: Defines behavior and rules.
- `HumanMessage`: Represents user input.
- `AIMessage`: Represents model output.

## 05.7 Chat prompt template: `06_chat_prompt_tempelate.py`

`ChatPromptTemplate` combines system and human messages.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

chat_template = ChatPromptTemplate([
    ("system", "You are a helpful {domain} expert."),
    ("human",
     "Explain {topic} in detail with real-world applications.")
])

prompt = chat_template.invoke({
    "domain": "machine learning",
    "topic": "supervised and unsupervised learning"
})

response = model.invoke(prompt)
print(response.content)
```

## 05.8 Conversation history placeholder: `07_chat_conversation_messagePlaceholder.py`

`MessagesPlaceholder` inserts previous conversation messages at a specific position.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

prompt_template = ChatPromptTemplate([
    ("system", "You are a helpful customer support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_query}")
])

chat_history = []

with open("05_prompts/07_chat_history.txt", "r") as file:
    chat_history.extend(file.readlines())

prompt = prompt_template.invoke({
    "chat_history": chat_history,
    "user_query": "How many days will it take to receive my order?"
})

response = model.invoke(prompt)
print(response.content)
```

In production, chat history should come from a database or session store, not only a text file.

---

# 06. Structured output

Structured output makes an LLM return data with a fixed shape instead of only free text.

## TypedDict

TypedDict represents a dictionary schema for static type checking.

```python
from typing import TypedDict


class Person(TypedDict):
    name: str
    age: int
    email: str


person: Person = {
    "name": "John Doe",
    "age": 30,
    "email": "john123@gmail.com"
}

print(person["name"])
```

TypedDict is mainly for Python typing. Pydantic provides runtime validation.

## Structured output using TypedDict

```python
import os
from typing import TypedDict, Annotated, Optional, Literal
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)


class Review(TypedDict):
    product_name: Annotated[str, "Product name"]
    key_themes: Annotated[
        Optional[list[str]],
        "Important topics in the review"
    ]
    summary: Annotated[str, "Brief review summary"]
    sentiment: Annotated[
        Literal["positive", "negative"],
        "Overall review sentiment"
    ]
    pros: Annotated[
        Optional[list[str]],
        "Positive points"
    ]
    cons: Annotated[
        Optional[list[str]],
        "Negative points"
    ]


structured_model = model.with_structured_output(Review)

response = structured_model.invoke(
    "The laptop is usable, but performance becomes slow with "
    "multiple applications and the speakers are poor."
)

print(response)
print(response["sentiment"])
```

## Pydantic model

Pydantic validates values at runtime.

```python
from typing import Optional, Literal
from pydantic import BaseModel, Field, EmailStr


class Student(BaseModel):
    name: str = Field(..., description="Student name")
    age: int = Field(..., description="Student age")
    department: Optional[str] = Field(
        None,
        description="Enrolled department"
    )
    result: Optional[Literal["Pass", "Fail"]] = Field(
        None,
        description="Semester result"
    )
    email: EmailStr = Field(..., description="Valid email address")
    cgpa: float = Field(
        gt=0,
        lt=4,
        description="CGPA in the range of 0 to 4"
    )


student = Student(
    name="John Doe",
    age=20,
    department="Computer Science",
    email="abc@gmail.com",
    cgpa=3.9
)

print(student.model_dump())
print(student.model_dump_json())
```

## Structured output using Pydantic

```python
import os
import json
from typing import Optional, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)


class Review(BaseModel):
    product_name: str = Field(..., description="Product name")
    key_themes: Optional[list[str]] = Field(
        None,
        description="Key topics"
    )
    summary: str = Field(..., description="Short summary")
    sentiment: Literal["positive", "negative"] = Field(
        ...,
        description="Overall sentiment"
    )
    pros: Optional[list[str]] = Field(None, description="Pros")
    cons: Optional[list[str]] = Field(None, description="Cons")


structured_model = model.with_structured_output(Review)

response = structured_model.invoke(
    "The laptop is usable, but performance becomes slow with "
    "multiple applications and the speakers are poor."
)

print(response)
print(response.model_dump())
print(response.model_dump()["sentiment"])
```

## Structured output using JSON Schema

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

json_schema = {
    "title": "Review",
    "description": "Product review schema",
    "type": "object",
    "properties": {
        "product_name": {"type": "string"},
        "key_themes": {
            "type": "array",
            "items": {"type": "string"}
        },
        "summary": {"type": "string"},
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative"]
        },
        "pros": {
            "type": ["array", "null"],
            "items": {"type": "string"}
        },
        "cons": {
            "type": ["array", "null"],
            "items": {"type": "string"}
        }
    },
    "required": [
        "product_name",
        "key_themes",
        "summary",
        "sentiment"
    ]
}

structured_model = model.with_structured_output(json_schema)

response = structured_model.invoke(
    "The laptop is usable, but performance becomes slow with "
    "multiple applications and the speakers are poor."
)

print(response)
```

---

# 07. Output parsers

An output parser converts raw model output into a useful Python format.

## String output parser with Gemini

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

prompt1 = PromptTemplate(
    template="Define {topic} in detail in technical terms.",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Create a 5-line summary of: {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = (
    prompt1
    | model
    | parser
    | prompt2
    | model
    | parser
)

print(chain.invoke({"topic": "AI"}))
```

`StrOutputParser` extracts clean text from an `AIMessage`.

## String output parser with Hugging Face

```python
from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

generator = pipeline("text-generation", model="gpt2")

llm = HuggingFacePipeline(pipeline=generator)

template1 = PromptTemplate(
    template="Define {topic} in technical terms.",
    input_variables=["topic"]
)

template2 = PromptTemplate(
    template="Make a 5-line summary of: {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = (
    template1
    | llm
    | parser
    | template2
    | llm
    | parser
)

print(chain.invoke({"topic": "AI"}))
```

## JSON output parser

`JsonOutputParser` tells the model to return JSON and converts the result into a Python dictionary.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

parser = JsonOutputParser()

template = PromptTemplate(
    template="""
Give me the name, age, and city of a fictional person.

{format_instructions}
""",
    input_variables=[],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

chain = template | model | parser

result = chain.invoke({})
print(result)
print(type(result))
```

## Structured output parser

`StructuredOutputParser` creates parser instructions from named response schemas.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import (
    StructuredOutputParser,
    ResponseSchema
)

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

schemas = [
    ResponseSchema(
        name="Fact_1",
        description="First fact about Python"
    ),
    ResponseSchema(
        name="Fact_2",
        description="Second fact about Python"
    ),
    ResponseSchema(
        name="Fact_3",
        description="Third fact about Python"
    )
]

parser = StructuredOutputParser.from_response_schemas(schemas)

template = PromptTemplate(
    template="Give 3 facts about {topic}.\n{format_instructions}",
    input_variables=["topic"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

chain = template | model | parser

result = chain.invoke({"topic": "Python programming"})
print(result)
```

## Pydantic output parser

```python
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field, EmailStr
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)


class Person(BaseModel):
    name: str = Field(..., description="The person's name")
    age: int = Field(..., description="The person's age")
    email: EmailStr = Field(..., description="The person's email")


parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="""
Give me the name, age, and email of a fictional {details}.

{format_instructions}
""",
    input_variables=["details"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

chain = template | model | parser

result = chain.invoke({"details": "person"})
print(result)
print(result.name)
```

---

# 08. Chains

## Simple chain

A simple chain connects a prompt, model, and parser.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = PromptTemplate(
    template="Generate 3 facts about {topic}.",
    input_variables=["topic"]
)

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"topic": "AI"})
print(result)

chain.get_graph().print_ascii()
```

## Sequential chain

The output of one stage becomes input to the next stage.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

prompt1 = PromptTemplate(
    template="Explain {topic} in detail and provide 3 examples.",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Summarize this text in 5 points:\n{text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"topic": "Artificial Intelligence"})
print(result)
```

Flow:

```text
topic -> detailed explanation -> summarization -> final result
```

## Parallel chain

`RunnableParallel` runs independent chains at the same time and combines their results.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model1 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

model2 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

model3 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

notes_prompt = PromptTemplate(
    template="Generate short notes about {topic}.",
    input_variables=["topic"]
)

quiz_prompt = PromptTemplate(
    template="Make 10 quiz questions about {topic}.",
    input_variables=["topic"]
)

final_prompt = PromptTemplate(
    template="""
Merge these sections into one educational document.

NOTES:
{notes}

QUIZ QUESTIONS:
{quiz_questions}
""",
    input_variables=["notes", "quiz_questions"]
)

parser = StrOutputParser()

parallel = RunnableParallel({
    "notes": notes_prompt | model1 | parser,
    "quiz_questions": quiz_prompt | model2 | parser
})

chain = parallel | final_prompt | model3 | parser

print(chain.invoke({"topic": "Python programming"}))
```

## Conditional chain

`RunnableBranch` sends input to a branch based on a condition.

```python
import os
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)
from langchain_core.runnables import RunnableBranch, RunnableLambda

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)


class ClassificationResult(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        ...,
        description="Review sentiment"
    )


classification_parser = PydanticOutputParser(
    pydantic_object=ClassificationResult
)

classification_prompt = PromptTemplate(
    template="""
Classify the text as positive or negative.

Text: {text}
{format_instructions}
""",
    input_variables=["text"],
    partial_variables={
        "format_instructions":
            classification_parser.get_format_instructions()
    }
)

positive_prompt = PromptTemplate(
    template="Write a 2-sentence response to positive feedback: {text}",
    input_variables=["text"]
)

negative_prompt = PromptTemplate(
    template="Write a 2-sentence response to negative feedback: {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

classification_chain = (
    classification_prompt
    | model
    | classification_parser
)

positive_chain = positive_prompt | model | parser
negative_chain = negative_prompt | model | parser

branch = RunnableBranch(
    (
        lambda result: result.sentiment == "positive",
        positive_chain
    ),
    (
        lambda result: result.sentiment == "negative",
        negative_chain
    ),
    RunnableLambda(
        lambda result: "Invalid sentiment classification"
    )
)

chain = classification_chain | branch

result = chain.invoke({
    "text": "This is a terrible phone. The experience was bad."
})

print(result)
```

## Retrieval QA chain

This chain loads a PDF, splits it into chunks, creates embeddings, stores vectors in FAISS, retrieves relevant chunks, and answers a query.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    dimensions=32
)

loader = PyPDFLoader("sample.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0
)

chunks = splitter.split_documents(documents)

vector_store = FAISS.from_documents(
    chunks,
    embedding_model
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=model,
    retriever=retriever
)

query = "What is the main topic of the document?"

answer = qa_chain.invoke(query)
print(answer)
```

# Learning sequence

```text
API setup
-> Hugging Face models
-> Embeddings
-> Document similarity
-> Prompts
-> Structured output
-> Output parsers
-> Simple chains
-> Sequential chains
-> Parallel chains
-> Conditional chains
-> Retrieval QA
```
