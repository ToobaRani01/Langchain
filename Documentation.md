# LangChain Practical Guide


## Index

- [LangChain kia hai?](#langchain-kia-hai)
  - Basic LangChain concepts
- [Environment setup](#environment-setup)
  - `.env` file
  - Required packages
  - Environment variables load karna
- [Google Gemini API](#google-gemini-api)
  - Available models check karna
  - Simple Gemini chat
  - Gemini conversation memory
- [Hugging Face API](#hugging-face-api)
  - Local Transformers pipeline
  - Hugging Face endpoint in LangChain
  - Hugging Face pipeline in LangChain
- [Embedding models](#embedding-models)
  - Ek text ka embedding
  - Multiple documents ke embeddings
- [Document similarity aur RAG](#document-similarity-aur-rag)
  - Cosine similarity
  - RAG workflow
- [Prompts](#prompts)
  - Static prompt
  - Dynamic prompt
  - Prompt save aur reuse
  - Terminal chatbot
  - Chat message types
  - Chat prompt template
  - Conversation history placeholder
- [Structured output](#structured-output)
  - TypedDict
  - Pydantic
  - JSON Schema
- [Output parsers](#output-parsers)
  - String output parser
  - JSON output parser
  - Structured output parser
  - Pydantic output parser
- [Chains](#chains)
  - Simple chain
  - Sequential chain
  - Parallel chain
  - Conditional chain
  - Retrieval QA chain
- [Runnables](#runnables)
  - Runnable basics
  - Runnable Sequence
  - Runnable Passthrough
  - Runnable Parallel
  - Runnable Lambda
  - Runnable Branch


---

# LangChain kia hai?

LangChain Python aur JavaScript applications ke liye ek framework hai jo large language models ko structured aur reusable components se connect karta hai.

Usay isliye use kiya jata hai taake application ka code:

- prompts ko manage kar sakay
- chat history ko maintain kar sakay
- APIs aur documents se connect ho
- model ka output parse kar sakay
- multiple steps ko chain bana kar run kar sakay

## Basic LangChain concepts

| Term | Simple meaning |
|---|---|
| LLM | A trained model jo text generate karta hai |
| Prompt | Model ko diya gaya instruction |
| Chain | Multiple steps ka ordered workflow |
| Embedding | Text ka numeric vector representation |
| Vector store | Similar text vectors ko store aur search karne ki database |
| Retriever | Query ke related documents find karta hai |
| Parser | Model output ko useful format mein convert karta hai |
| Runnable | LangChain component jis par `invoke()` chalti hai |

---

# Environment setup

## Kia code?

API key aur required Python packages setup ki jaati hain. API key ko source code mein direct likhne ke bajaye `.env` file mein rakha jata hai.

### `.env` file

```env
GEMINI_API_KEY=your_gemini_api_key
Huggingtoken=your_huggingface_token
```

### Packages install karna

```bash
pip install python-dotenv langchain langchain-core langchain-google-genai
pip install langchain-classic langchain-community langchain-huggingface
pip install google-genai transformers torch scikit-learn faiss-cpu pypdf
```

### Environment variable load karna

```python
import os
from dotenv import load_dotenv

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
huggingface_token = os.getenv("Huggingtoken")

if not gemini_api_key:
    raise RuntimeError("GEMINI_API_KEY is not set")
```

**Hard terms:**

- **Environment variable:** System ya `.env` mein stored configuration value.
- **dotenv:** `.env` file ko Python process mein load karne wali library.
- **API key:** External service ko verify karne wala secret credential.

API key ko GitHub ya public place par upload mat karo.

---

# Google Gemini API

## Google Gemini models check karna

### Yeh code kia karta hai?

Google account ke available Gemini models ki list print karta hai aur LangChain ki installed version bhi show karta hai.

```python
import os
import langchain
from dotenv import load_dotenv
from google.genai import Client

load_dotenv()

print("LangChain version:", langchain.__version__)

client = Client(api_key=os.getenv("GEMINI_API_KEY"))

for model in client.models.list():
    print(model.name)
```

## Simple Gemini chat

### Yeh code kia karta hai?

Ek Gemini chat model create karta hai, usay ek question deta hai, aur model ka answer print karta hai.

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

**Important settings:**

- `model`: Kon sa Gemini model use ho raha hai.
- `temperature`: Response kitna predictable ya creative ho.
- `max_output_tokens`: Answer ki maximum length.
- `invoke()`: Model ko input bhejne ka method.
- `response.content`: Model se mila text answer.

**Temperature ki simple guidance:**

- `0.0`–`0.2`: Accurate, factual aur stable results
- `0.3`–`0.7`: Balanced creativity
- `0.8`–`1.0`: Zyada creative aur variable results

## Gemini conversation memory

### Yeh code kia karta hai?

Gemini ke saath conversation chain banata hai aur previous messages ko `ConversationBufferMemory` mein rakhta hai.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2,
    max_output_tokens=5000
)

memory = ConversationBufferMemory()

conversation = ConversationChain(
    llm=llm,
    memory=memory
)

answer = conversation.run(
    "What is the President of Pakistan? Include years of service."
)
print(answer)
```

**Memory means:**

Model ko har turn mein previous conversation ka context milta hai.

**Examples:**

- User: Mera naam Ali hai.
- User: Mera naam kia hai?
- Memory ki wajah se model “Ali” bata sakta hai.

---

# Hugging Face API

Hugging Face models ko:

1. Local machine par run kiya ja sakta hai.
2. Hugging Face Inference API se remote use kiya ja sakta hai.

## Local Transformers pipeline

### Yeh code kia karta hai?

Hugging Face `transformers` library se GPT-2 model load karta hai aur prompt ka text generation output deta hai.

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="gpt2"
)

result = generator(
    "Briefly define AI in technical terms.",
    max_new_tokens=100
)

print(result[0]["generated_text"])
```

**Pipeline:** Input ko model ke required format se process aur output return karta hai.

## Hugging Face endpoint in LangChain

### Yeh code kia karta hai?

Hugging Face hosted model ko LangChain chat wrapper ke through call karta hai.

```python
import os
from dotenv import load_dotenv
from langchain_huggingface import (
    HuggingFaceEndpoint,
    ChatHuggingFace
)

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

**401 Unauthorized error ki common wajah:**

- Hugging Face token missing hai.
- Token invalid hai.
- Model private ya restricted hai.
- Account ko model access ki permission nahi hai.

## Hugging Face pipeline in LangChain

### Yeh code kia karta hai?

Local GPT-2 pipeline ko LangChain ke `ChatHuggingFace` wrapper mein convert karta hai.

```python
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFacePipeline
)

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

**Wrapper:** Kisi external ya third-party model ko LangChain ke common interface ke andar fit karta hai.

---

# Embedding models

Embedding text ko numbers ki list mein convert karti hai. Is list ko **vector** kaha jata hai.

Semantically similar text ke vectors aksar ek doosre ke close hote hain.

## Ek text ka embedding

### Yeh code kia karta hai?

Ek string ko numeric vector mein convert karta hai aur vector ki length print karta hai.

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

## Multiple documents ke embeddings

### Yeh code kia karta hai?

Document list ke har text item ka separate embedding vector banata hai.

```python
documents = [
    "Tooba Rani",
    "Aisha",
    "Esha",
    "Yusra"
]

vectors = embedding_model.embed_documents(documents)
print(vectors[0])
```

**embed_query() vs embed_documents():**

- `embed_query()`: User search text ke liye
- `embed_documents()`: Store karne wale documents ya document chunks ke liye

**Embedding model use cases:**

- Semantic search
- Similar document find karna
- RAG
- Duplicate text detection
- Clustering

---

# Document similarity aur RAG

## Cosine similarity

### Yeh code kia karta hai?

Ek query ko documents ke vectors se compare karta hai aur sabse relevant document return karta hai.

Cosine similarity two vectors ke beech angle ki similarity batati hai:

- `1` ke qareeb: Bahut similar
- `0` ke qareeb: Similarity kam ya none
- `-1` ke qareeb: Opposite meaning

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    dimensions=32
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

scores = cosine_similarity(
    [query_vector],
    document_vectors
)[0]

index, score = sorted(
    list(enumerate(scores)),
    key=lambda item: item[1]
)[-1]

print(documents[index])
print("Similarity score:", score)
```

## RAG kia hai?

RAG ka full form **Retrieval-Augmented Generation** hai.

RAG model ko answer se pehle relevant external data provide karta hai.

```text
PDF/document load
-> text split into chunks
-> chunks convert to embeddings
-> embeddings store in vector database
-> user query embed
-> similar chunks retrieve
-> retrieved context + question send to LLM
-> final answer generate
```

**Chunk:** Badi document ko split karne ke baad chota text section.

**Vector database:** Embeddings ko store aur fast similarity search ke liye use hoti hai.

**Retriever:** User query ke according relevant chunks nikalta hai.

---

# Prompts

## Prompt kia hai?

Prompt woh instruction hai jo model ko diya jata hai. Ismein task, context, input aur expected format ho sakta hai.

Ek useful prompt mein usually ye cheezen hoti hain:

- **Role:** Model kis role mein act kare
- **Task:** Kya karna hai
- **Context:** Necessary background
- **Constraints:** Rules aur limitations
- **Output format:** Answer kis format mein ho

Example structure:

```text
Role: You are a helpful Python tutor.
Task: Explain Python decorators.
Context: User is a beginner.
Constraints: Use simple language and 5 examples.
Output: Start with a short explanation.
```

## Static prompt: `01_prompts.py`

### Yeh code kia karta hai?

Streamlit ke text box se direct user prompt leta hai aur model ko raw text bhejta hai.

```python
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


def ask_model(user_input: str) -> str:
    load_dotenv()

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.1
    )

    response = model.invoke(user_input)
    return response.content


st.header("Research Tool")

user_input = st.text_input("Enter your prompt:")

if st.button("Submit"):
    st.write("### Response")
    st.write(ask_model(user_input))
```

**Static prompt:** Prompt ka structure fixed hota hai aur user sirf main text change karta hai.

## Dynamic prompt: `02_dynamic_prompts.py`

### Yeh code kia karta hai?

`PromptTemplate` mein dynamic values fill karta hai. Example mein paper title, style aur length user UI se select karta hai.

```python
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate


def summarize_paper(paper_title, style, length):
    load_dotenv()

    model = GoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.1
    )

    template = PromptTemplate(
        template="""
Summarize the research paper '{paper_title}'.

Explanation style: {style}
Explanation length: {length}

Include relevant formulas and real-world analogies.
""",
        input_variables=["paper_title", "style", "length"],
        validate_template=True
    )

    prompt = template.invoke({
        "paper_title": paper_title,
        "style": style,
        "length": length
    })

    return model.invoke(prompt)


paper_title = st.selectbox(
    "Paper title",
    ["AI in Healthcare", "Climate Change", "Deep Learning"]
)

style = st.selectbox(
    "Style",
    ["Formal", "Informal", "Technical", "Mathematical"]
)

length = st.selectbox(
    "Length",
    ["Short", "Medium", "Long"]
)

if st.button("Summarize"):
    st.write(summarize_paper(paper_title, style, length))
```

**Placeholder:** `{paper_title}` jese template variables jo runtime par real values se replace hotay hain.

**validate_template=True:** Check karta hai ke template variables aur `input_variables` matching hain.

## Prompt save karna: `03_prompt_generator.py`

### Yeh code kia karta hai?

Reusable prompt template ko JSON file mein save karta hai.

```python
from langchain_core.prompts import PromptTemplate

prompt_template = PromptTemplate(
    template="""
Summarize '{paper_title}'.

Style: {style_input}
Length: {length_input}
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

**Reusable prompt:** Bar bar same instruction structure use karne ke liye alag file mein save kiya gaya template.

## Saved prompt reuse: `03_prompt_reuse.py`

### Yeh code kia karta hai?

`prompt.json` load karta hai aur JSON template mein dynamic values fill karta hai.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import load_prompt

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)

prompt_template = load_prompt("prompt.json")

prompt = prompt_template.invoke({
    "paper_title": "AI in Healthcare",
    "style_input": "Technical",
    "length_input": "Medium"
})

response = model.invoke(prompt)
print(response.content)
```

`load_prompt()` saved template ko dobara project mein use karta hai.

## Terminal chatbot: `04_simple_chatbot.py`

### Yeh code kia karta hai?

Terminal se continuous conversation leta hai aur user/AI messages ko Python list mein store karta hai.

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

Yeh **in-memory history** hai: Program band honay par history khatam ho jati hai.

## Chat message types: `05_chat_messages_type.py`

### Yeh code kia karta hai?

Plain strings ke bajaye LangChain ke role-based message objects use karta hai.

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
        content="Difference between supervised and unsupervised learning?"
    )
]

response = model.invoke(messages)
messages.append(AIMessage(content=response.content))

print(response.content)
```

**Message types:**

- `SystemMessage`: Model ke behavior aur rules
- `HumanMessage`: User ka message
- `AIMessage`: Model ka previous response

## Chat prompt template: `06_chat_prompt_tempelate.py`

### Yeh code kia karta hai?

System aur human roles ko ek reusable chat template mein combine karta hai.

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
    ("human", "Explain {topic} with real-world examples.")
])

prompt = chat_template.invoke({
    "domain": "machine learning",
    "topic": "supervised and unsupervised learning"
})

response = model.invoke(prompt)
print(response.content)
```

**ChatPromptTemplate:** Chat conversation ka complete prompt format define karta hai.

## Conversation history placeholder: `07_chat_conversation_messagePlaceholder.py`

### Yeh code kia karta hai?

Purani conversation ko system prompt aur current user question ke darmiyan insert karta hai.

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
    ("system", "You are a customer support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_query}")
])

chat_history = []

with open("05_prompts/07_chat_history.txt", "r") as file:
    chat_history.extend(file.readlines())

prompt = prompt_template.invoke({
    "chat_history": chat_history,
    "user_query": "How many days will delivery take?"
})

response = model.invoke(prompt)
print(response.content)
```

**MessagesPlaceholder:** Template ke andar dynamic chat history ki position reserve karta hai.

---

# Structured output

Structured output se model free text ke bajaye fixed fields aur format return karta hai.

Example:

```json
{
  "name": "Laptop",
  "summary": "Good performance with weak speakers",
  "sentiment": "negative"
}
```

Structured output ke 3 common approaches hain:

1. TypedDict
2. Pydantic model
3. JSON Schema

## TypedDict

### Yeh code kia karta hai?

Python dictionary ki keys aur data types define karta hai. Yeh type hinting deta hai; runtime validation automatically nahi karta.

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

**TypedDict:** IDE aur static type checker ko structure batata hai.

## Gemini structured output: TypedDict

### Yeh code kia karta hai?

Review text ko fixed fields mein extract karta hai: product name, summary, sentiment, pros aur cons.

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
        "Important review topics"
    ]
    summary: Annotated[str, "Short review summary"]
    sentiment: Annotated[
        Literal["positive", "negative"],
        "Overall sentiment"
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

**Optional:** Field ki value ho bhi sakti hai aur missing bhi.

**Literal:** Field sirf listed values mein se ek hi accept karegi.

**Annotated:** Field ke saath extra description add karta hai.

## Pydantic basics

### Yeh code kia karta hai?

Student ka Pydantic model banata hai aur wrong ya invalid values ko runtime par validate karta hai.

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
        description="CGPA from 0 to 4"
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

**Pydantic:** Runtime par data shape aur data types validate karta hai.

**Field(...):** Required field.

**Field(default):** Optional ya default field.

**EmailStr:** Email format validate karta hai.

## Gemini structured output: Pydantic

### Yeh code kia karta hai?

Gemini se review extract karta hai aur response ko Pydantic object mein convert karta hai.

```python
import os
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
    product_name: str
    key_themes: Optional[list[str]] = None
    summary: str
    sentiment: Literal["positive", "negative"]
    pros: Optional[list[str]] = None
    cons: Optional[list[str]] = None


structured_model = model.with_structured_output(Review)

response = structured_model.invoke(
    "The laptop is usable, but performance becomes slow with "
    "multiple applications and the speakers are poor."
)

print(response)
print(response.model_dump())
print(response.sentiment)
```

**model_dump():** Pydantic object ko Python dictionary mein convert karta hai.

**model_dump_json():** Pydantic object ko JSON string mein convert karta hai.

## JSON Schema structured output

### Yeh code kia karta hai?

Python dictionary mein JSON Schema define karta hai aur model ko wahi structure mein answer dene ko kehta hai.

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
    "The laptop is usable, but performance becomes slow "
    "with multiple applications."
)

print(response)
```

**JSON Schema:** JSON object ki keys, types aur required fields describe karta hai.

**required:** In fields ka hona mandatory hai.

**enum:** Sirf listed values allowed hain.

---

# Output parsers

Output parser model ki raw output ko clean aur usable format mein convert karta hai.

Common parsers:

| Parser | Output |
|---|---|
| `StrOutputParser` | Plain text |
| `JsonOutputParser` | Python dictionary |
| `StructuredOutputParser` | Named fields |
| `PydanticOutputParser` | Pydantic object |

## `StrOutputParser` with Gemini

### Yeh code kia karta hai?

Pehli chain detailed definition banati hai, parser usay plain text mein convert karta hai, phir dusri chain 5-line summary banati hai.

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

definition_prompt = PromptTemplate(
    template="Define {topic} in technical terms.",
    input_variables=["topic"]
)

summary_prompt = PromptTemplate(
    template="Create a 5-line summary of:\n{text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = (
    definition_prompt
    | model
    | parser
    | summary_prompt
    | model
    | parser
)

print(chain.invoke({"topic": "AI"}))
```

**Pipe `|`:** Ek component ka output aglay component ko bhejta hai.

## `StrOutputParser` with Hugging Face

### Yeh code kia karta hai?

Hugging Face GPT-2 ko strings ke saath use karta hai aur result ko clean text mein return karta hai.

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
    template="Make a 5-line summary of:\n{text}",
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

## `JsonOutputParser`

### Yeh code kia karta hai?

Model se fictional person ka name, age aur city JSON format mein mangta hai aur output ko Python dictionary mein convert karta hai.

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
        "format_instructions":
            parser.get_format_instructions()
    }
)

chain = template | model | parser

result = chain.invoke({})
print(result)
print(type(result))
```

**get_format_instructions():** Parser ko model ko JSON format samjhanay ke instructions banata hai.

## `StructuredOutputParser`

### Yeh code kia karta hai?

Response ke named fields define karta hai aur model ko un fields mein answer dene ko kehta hai.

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
    ResponseSchema(name="Fact_1", description="First Python fact"),
    ResponseSchema(name="Fact_2", description="Second Python fact"),
    ResponseSchema(name="Fact_3", description="Third Python fact")
]

parser = StructuredOutputParser.from_response_schemas(schemas)

template = PromptTemplate(
    template="Give 3 facts about {topic}.\n{format_instructions}",
    input_variables=["topic"],
    partial_variables={
        "format_instructions":
            parser.get_format_instructions()
    }
)

chain = template | model | parser

print(chain.invoke({"topic": "Python programming"}))
```

**ResponseSchema:** Ek expected output field aur uski description define karta hai.

## `PydanticOutputParser`

### Yeh code kia karta hai?

Model output ko Pydantic `Person` model ke according validate aur parse karta hai.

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
    name: str = Field(..., description="Person name")
    age: int = Field(..., description="Person age")
    email: EmailStr = Field(..., description="Valid email")


parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="""
Give the name, age, and email of a fictional person.

{format_instructions}
""",
    input_variables=[],
    partial_variables={
        "format_instructions":
            parser.get_format_instructions()
    }
)

chain = template | model | parser

result = chain.invoke({})
print(result)
print(result.name)
```

---

# Chains

Chain ek workflow hai jis mein model, prompt, parser aur doosray components pipe operator se connected hotay hain.

## Chain types

| Chain type | Use |
|---|---|
| Simple | Ek prompt aur ek model call |
| Sequential | Output aglay step ko input jata hai |
| Parallel | Multiple independent steps ek saath chalti hain |
| Conditional | Result ke mutabiq specific branch chalti hai |
| Retrieval QA | Retrieved documents ke context se answer banata hai |

## Simple chain

### Yeh code kia karta hai?

Prompt se topic leta hai, model se 3 facts mangta hai aur result ko plain text mein return karta hai.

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

**Graph:** Chain ke components aur data flow ko visual text diagram mein show karta hai.

Flow:

```text
topic -> prompt -> model -> parser -> text
```

## Sequential chain

### Yeh code kia karta hai?

Pehla step topic ki detailed explanation banata hai. Us output ko dusray prompt mein pass kiya jata hai aur summary banai jati hai.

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

explanation_prompt = PromptTemplate(
    template="Explain {topic} in detail and give 3 examples.",
    input_variables=["topic"]
)

summary_prompt = PromptTemplate(
    template="Summarize this text in 5 points:\n{text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = (
    explanation_prompt
    | model
    | parser
    | summary_prompt
    | model
    | parser
)

print(chain.invoke({"topic": "Artificial Intelligence"}))
```

**Sequential chain:** Har step apne previous step ka result use karta hai.

```text
topic
-> detailed explanation
-> summary
-> final answer
```

## Parallel chain

### Yeh code kia karta hai?

Notes aur quiz questions ko separate branches mein ek saath generate karta hai, phir dono ko merge karta hai.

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

**RunnableParallel:** Independent steps ko ek saath run karta hai.

**Parallel chain kab use karein?**

- Notes aur quiz separate generate karne hon
- Multiple summaries ek saath banana hon
- Same input par multiple independent analysis hon

## Conditional chain

### Yeh code kia karta hai?

Pehlay text ko positive ya negative classify karta hai. Result ke hisaab se positive ya negative feedback chain select karta hai.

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
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda
)

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1
)


class ClassificationResult(BaseModel):
    sentiment: Literal["positive", "negative"]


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
    template="Reply to this positive feedback in 2 sentences:\n{text}",
    input_variables=["text"]
)

negative_prompt = PromptTemplate(
    template="Reply to this negative feedback in 2 sentences:\n{text}",
    input_variables=["text"]
)

text_parser = StrOutputParser()

classification_chain = (
    classification_prompt
    | model
    | classification_parser
)

positive_chain = positive_prompt | model | text_parser
negative_chain = negative_prompt | model | text_parser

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

print(chain.invoke({
    "text": "This is a terrible phone. The experience was bad."
}))
```

**RunnableBranch:** Result ke condition ke mutabiq next chain select karta hai.

**Lambda:** Inline function jo condition ya simple transformation perform karti hai.

Flow:

```text
text
-> classify
-> positive? positive response
-> negative? negative response
-> otherwise fallback
```

## Retrieval QA chain

### Yeh code kia karta hai?

PDF load karta hai, text ko chunks mein split karta hai, FAISS vector store banata hai aur relevant context se user ke sawal ka answer deta hai.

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

answer = qa_chain.invoke(
    "What is the main topic of the document?"
)

print(answer)
```

**FAISS:** Fast vector similarity search library.

**chunk_overlap:** Adjacent chunks ke darmiyan shared text ki size.

**k=5:** Query ke liye top 5 most relevant chunks return karega.

---

# Runnables

## Runnable kia hai?

Runnable LangChain ka reusable workflow component hai. Har runnable ka common interface hota hai aur `invoke()`, `batch()` aur `stream()` jese methods use kiye ja sakte hain.

Common runnable components:

- `PromptTemplate`: User input ko prompt mein format karta hai.
- `ChatModel`: Prompt receive karke model response return karta hai.
- `OutputParser`: Model response ko required format mein convert karta hai.
- `RunnableSequence`: Steps ko order mein execute karta hai.
- `RunnablePassthrough`: Input ko unchanged forward karta hai.
- `RunnableParallel`: Independent branches ko same time par execute karta hai.
- `RunnableLambda`: Python function ko runnable bana deta hai.
- `RunnableBranch`: Condition ke mutabiq alag runnable select karta hai.

```python
from langchain_core.runnables import Runnable

class MultiplyByTwo(Runnable):
    def invoke(self, input_data, config=None):
        return input_data * 2

runnable = MultiplyByTwo()
print(runnable.invoke(5))  # 10
```

**Pipe operator:** LangChain mein `|` runnable components ko sequence mein connect karta hai.

```text
input -> PromptTemplate -> Model -> OutputParser -> output
```

---

## RunnableSequence

`RunnableSequence` multiple runnables ko ek ordered chain mein chalaata hai. Har step ka output aglay step ka input banata hai.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2
)

prompt = PromptTemplate(
    template="Write a poem about {topic}",
    input_variables=["topic"]
)

parser = StrOutputParser()

chain = RunnableSequence(prompt, model, parser)
# Pipe syntax bhi use kiya ja sakta hai:
# chain = prompt | model | parser

print(chain.invoke({"topic": "Nature"}))
```

**Sequence flow:**

```text
{"topic": "Nature"}
-> format prompt
-> Gemini model
-> string output
```

---

## RunnablePassthrough

`RunnablePassthrough` input ko bina change kiye aagay pass karta hai. `RunnableParallel` ke saath original input aur transformed output ko dono rakhne ke liye useful hai.

```python
from langchain_core.runnables import RunnablePassthrough

passthrough = RunnablePassthrough()

print(passthrough.invoke("Hello"))
# Hello

print(passthrough.invoke({"topic": "AI"}))
# {"topic": "AI"}
```

---

## RunnableParallel

`RunnableParallel` ek hi input par multiple branches ko ek saath run karta hai aur result ko dictionary mein return karta hai.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough
)

load_dotenv()

model1 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2
)

model2 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2
)

essay_prompt = PromptTemplate(
    template="Write a short essay on {topic}",
    input_variables=["topic"]
)

mcq_prompt = PromptTemplate(
    template="Write 10 MCQs on {topic}",
    input_variables=["topic"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "original_input": RunnablePassthrough(),
    "essay": essay_prompt | model1 | parser,
    "mcqs": mcq_prompt | model2 | parser
})

result = parallel_chain.invoke({"topic": "Artificial Intelligence"})
print(result["original_input"])
print(result["essay"])
print(result["mcqs"])
```

**Note:** Parallel branches independently execute hoti hain. Branches ka result keys ke naam se dictionary mein milta hai.

---

## RunnableLambda

`RunnableLambda` normal Python function ko LangChain runnable mein convert karta hai. Yeh text transformation, counting, validation aur data extraction ke liye useful hai.

```python
from langchain_core.runnables import RunnableLambda

def word_counter(text):
    return len(text.split())

word_count_runnable = RunnableLambda(word_counter)

print(word_count_runnable.invoke("LangChain makes AI workflows reusable"))
# 6
```

### RunnableLambda ke saath joke aur word count

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence
)

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.3
)

prompt = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)

parser = StrOutputParser()

def word_counter(text):
    return len(text.split())

joke_chain = RunnableSequence(prompt, model, parser)

result_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_counter)
})

final_chain = RunnableSequence(joke_chain, result_chain)

result = final_chain.invoke({"topic": "AI"})
print(result["joke"])
print("Word count:", result["word_count"])
```

Flow:

```text
topic
-> joke generate
-> original joke aur word count parallel mein process
-> {"joke": ..., "word_count": ...}
```

---

## RunnableBranch

`RunnableBranch` condition ke hisaab se pehla matching runnable execute karta hai. Last runnable fallback hota hai.

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import (
    RunnableBranch,
    RunnablePassthrough,
    RunnableSequence
)
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2
)

summarize_prompt = PromptTemplate(
    template="Summarize this text in 3 points:\n{text}",
    input_variables=["text"]
)

# model aur parser ko apni application ke mutabiq set karein
summarize_chain = summarize_prompt | model | StrOutputParser()

branch_chain = RunnableBranch(
    (
        lambda text: len(text.split()) > 100,
        summarize_chain
    ),
    RunnablePassthrough()
)

result = branch_chain.invoke("A long report text ...")
print(result)
```

**RunnableBranch rules:**

- Har `(condition, runnable)` pair ko top se bottom check kiya jata hai.
- Pehla condition `True` ho to uska runnable execute hota hai.
- Baqi branches check nahi hoti.
- Last runnable fallback hota hai aur condition nahi leta.

---

## Kab konsa runnable use karein?

| Requirement | Runnable |
|---|---|
| Steps ko order mein run karna | `RunnableSequence` |
| Input ko unchanged pass karna | `RunnablePassthrough` |
| Multiple independent tasks ek saath run karna | `RunnableParallel` |
| Python function ko chain mein lagana | `RunnableLambda` |
| Condition ke hisaab se branch select karna | `RunnableBranch` |

**Rules to remember:**

- `invoke()` ek input deta hai aur ek output return karta hai.
- `batch()` ek saath multiple inputs process karta hai.
- `stream()` step-by-step ya token-by-token output deta hai.
- `RunnableLambda` mein pure aur predictable functions use karna best hai.