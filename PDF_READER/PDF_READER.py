from langchain_google_genai import ChatGoogleGenerativeAI  , GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableBranch , RunnableLambda
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# chat model  
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.1
)

# Embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    dimensions=32
)

# PDF LOADER
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# TEXT SPLITTER
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(documents)

# VECTOR STORE
vector_store = FAISS.from_documents(texts, embedding_model) 

# Retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# user query 
query = "What is the main topic of the document?"

# Retrieve relevant chunks
retrieved_docs = retriever.invoke(query)

# fetch the content of the retrieved documents
retrieved_texts = "\n".join([doc.page_content for doc in retrieved_docs])

# prompt template for the chat model

prompt_template = PromptTemplate(
    input_variables=["context", "query"],
    template=
    """You are a helpful assistant.
    Answer the question using only the provided context.
    Context:
    {context}

    Question:
    {query}

    If the answer is not present in the context, say you could not find it in the document.
    """
)

chain = prompt_template | model | StrOutputParser()

final_output = chain.invoke({
    "context": retrieved_texts,
    "query": query
})

print("Final Output:", final_output)


