
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq  # type: ignore
from langchain.chains import RetrievalQA
from langchain.chains.question_answering import load_qa_chain

# Load environment variables
load_dotenv()

# 🔑 API Key
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "your_fallback_key_here")

def create_llm():
    """Initialize Groq LLM."""
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant"
    )

# Case 1: PDF Q&A
def get_llm_chain(vectorstore):
    """LLM + retriever chain for PDF Q&A."""
    llm = create_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

# Case 2: General Chat
def get_llm_only():
    """Direct LLM chat (no retriever)."""
    llm = create_llm()
    return load_qa_chain(llm=llm, chain_type="stuff")
