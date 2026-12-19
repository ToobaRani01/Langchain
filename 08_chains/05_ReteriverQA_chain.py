from langchain_google_genai import ChatGoogleGenerativeAI  , GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

from langchain_classic.chains import RetrievalQA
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


# chain to retrieve relevant chunks and answer the user query
QA_chain = RetrievalQA.from_chain_type(
    llm=model,  
    retriever=retriever,
)
# user query 
query = "What is the main topic of the document?"

answer = QA_chain.invoke(query)
print("Final Output:", answer)


