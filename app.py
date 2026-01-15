


import streamlit as st
import os
from ingest import build_faiss_index
from rag_engine import answer_query
from config import *

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Document Chatbot",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0f1117;
}
.chat-user {
    background: #2b2f3a;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: white;
}
.chat-bot {
    background: #1e1f29;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: #eaeaea;
}
input {
    background-color: #1e1f29 !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
if "chat" not in st.session_state:
    st.session_state.chat = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "input_key" not in st.session_state:
    st.session_state.input_key = 0

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("Make sure to set your **GROQ_API_KEY** in `config.py`")
    if GROQ_API_KEY:
        st.success("API Key loaded")
    else:
        st.error("API Key not found")
    
    st.divider()
    
    uploaded_files = st.file_uploader(
        "Upload a PDF or text file",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if st.button("Build Knowledge Base") and uploaded_files:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        paths = []
        for file in uploaded_files:
            path = os.path.join(UPLOAD_DIR, file.name)
            with open(path, "wb") as f:
                f.write(file.read())
            paths.append(path)
        
        with st.spinner("Indexing documents..."):
            st.session_state.chunks = build_faiss_index(paths)
        st.success("Documents indexed successfully")

# ---------------- MAIN UI ----------------
st.markdown("## 📄 Chat with your document")

for role, message in st.session_state.chat:
    if role == "user":
        st.markdown(
            f"<div class='chat-user'>🧑 {message}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='chat-bot'>🤖 {message}</div>",
            unsafe_allow_html=True
        )

# ---------------- INPUT BAR ----------------
query = st.text_input(
    "Ask a question about your document:",
    placeholder="Type your question and press Enter...",
    key=f"query_input_{st.session_state.input_key}"
)

col1, col2 = st.columns([1, 5])

with col1:
    if st.button("Clear Chat"):
        st.session_state.chat = []
        st.session_state.input_key += 1
        st.rerun()

# Handle query submission
if query:
    if not st.session_state.chunks:
        st.warning("Please upload and index documents first.")
    else:
        st.session_state.chat.append(("user", query))
        with st.spinner("Thinking..."):
            answer, _ = answer_query(
                query,
                st.session_state.chunks,
                top_k=3
            )
        st.session_state.chat.append(("bot", answer))
        # Increment input_key to reset the input field
        st.session_state.input_key += 1
        st.rerun()