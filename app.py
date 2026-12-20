"""Streamlit UI for the PDF RAG chatbot. Run: streamlit run app.py"""
import streamlit as st

from rag import PDFChatbot

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 PDF RAG Chatbot")
st.caption("Upload PDFs, ask questions, get answers with page citations. "
           "Set OPENAI_API_KEY or GEMINI_API_KEY for LLM-generated answers; "
           "without a key it answers extractively from the retrieved chunks.")

if "bot" not in st.session_state:
    st.session_state.bot = PDFChatbot()
    st.session_state.indexed = set()
    st.session_state.messages = []

uploads = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
for f in uploads or []:
    if f.name not in st.session_state.indexed:
        try:
            n = st.session_state.bot.add_pdf(f.getvalue(), f.name)
            st.session_state.indexed.add(f.name)
            st.success(f"Indexed {f.name}: {n} chunks")
        except Exception as e:
            st.error(f"{f.name}: {e}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDF(s)…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not st.session_state.indexed:
            reply = "Upload a PDF first, then ask me anything about it."
        else:
            ans = st.session_state.bot.ask(question)
            reply = ans.text
            if ans.sources:
                reply += "\n\n**Sources:** " + ", ".join(
                    sorted({c.citation for c in ans.sources}))
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
