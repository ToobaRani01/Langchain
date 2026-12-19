# LangChain with Google Gemini

## What is LangChain?

LangChain is a framework for building applications with large language models (LLMs). It helps you combine prompts, memory, tools, and chaining logic into reusable workflows.

## Why use LangChain?

- **Composable workflows:** Build prompts, chains, and agents in a structured way.
- **Memory support:** Keep conversational state across turns.
- **Model flexibility:** Switch between providers with minimal code changes.
- **Easy integration:** Connect LLMs with APIs, tools, and custom logic.

## Setup with dotenv

Use a `.env` file to keep your Gemini API key secure and load it at runtime.

1. Create a `.env` file and add your key:

```env
GEMINI_API_KEY=your_api_key_here
```

2. Install the required packages:

```bash
pip install python-dotenv langchain-google-genai langchain-classic google-genai
```

3. Load the key in Python:

```python
import os
from dotenv import load_dotenv

load_dotenv()
API_key = os.getenv("GEMINI_API_KEY")

if not API_key:
    raise RuntimeError("GEMINI_API_KEY is not set")
```

## Example 1: List available Gemini models

```python
from google.genai import Client

client = Client(api_key=API_key)

print("Available models:")
for m in client.models.list():
    print(m.name)
```

## Example 2: Simple chat model

```python
from langchain_google_genai import ChatGoogleGenerativeAI
import os

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_API_KEY,
    temperature=0.9
)

response = model.invoke("What is the capital of Pakistan?")
print(response.content)
```

## Example 3: Chat model with memory and conversation chain

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    api_key=API_key,
    temperature=0.9
)

memory = ConversationBufferMemory()
model = ConversationChain(llm=llm, memory=memory)

response = model.run("What is the President of Pakistan? with years of service")
print(response)
```

## Notes

- Use the same API key variable consistently across examples.
- The model name may be written as `gemini-2.5-flash` or `models/gemini-2.5-flash` depending on the client usage.
- For production applications, prefer a secure secret manager instead of storing keys directly in source files.
