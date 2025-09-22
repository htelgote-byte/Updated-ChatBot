
import warnings
import logging
import streamlit as st  # type: ignore

# Local modules
from modules.chat import display_chat_history, handle_user_input, download_chat_history
from modules.pdf_handler import upload_pdfs, save_uploaded_files, load_and_split_pdfs
from modules.llm import get_llm_chain, get_llm_only
from modules.chroma_inspector import inspect_chroma

# LangChain imports for vectorstore
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

# Silence noisy logs
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# Streamlit config
st.set_page_config(page_title="ChatBot!", layout="wide")
st.title("🤖 ChatBot")

# -----------------------------
# Sidebar: Mode selector
# -----------------------------
mode = st.sidebar.radio("Choose Mode:", ["General Chat", "PDF Q&A"])

# -----------------------------
# Shared chat history
# -----------------------------
display_chat_history()

# -----------------------------
# Case 1: General Chat
# -----------------------------
if mode == "General Chat":
    st.info("💡 General Chat Mode: Direct Q&A with Groq")
    llm_chain = get_llm_only()

    def llm_func(prompt):
        return llm_chain.run({"input_documents": [], "question": prompt})

    handle_user_input(llm_func)

# -----------------------------
# Case 2: PDF Q&A
# -----------------------------
elif mode == "PDF Q&A":
    st.info("📘 PDF Mode: Answering from uploaded documents")

    uploaded_files, submitted = upload_pdfs()

    if uploaded_files and submitted:
        with st.spinner("⏳ Processing PDFs..."):
            # Save temp files
            file_paths = save_uploaded_files(uploaded_files)

            # Load + split PDFs
            docs = load_and_split_pdfs(file_paths)

            # Create embeddings + Chroma DB
            embeddings = HuggingFaceEmbeddings()
            vectorstore = Chroma.from_documents(
                docs, embeddings, persist_directory="chroma_db"
            )

            # Store in session
            st.session_state.vectorstore = vectorstore

    # Show inspector if vectorstore exists
    if "vectorstore" in st.session_state:
        inspect_chroma(st.session_state.vectorstore)
        qa_chain = get_llm_chain(st.session_state.vectorstore)

        def chain_func(prompt):
            result = qa_chain({"query": prompt})
            return result["result"]

        handle_user_input(chain_func)

# -----------------------------
# Download chat history
# -----------------------------
download_chat_history()


