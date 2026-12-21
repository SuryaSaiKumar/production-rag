import streamlit as st
from generator import generate

st.set_page_config(page_title="RAG Assistant", layout="centered")
st.title("📚 RAG Knowledge Base")
st.caption("48 Laws of Power · 1984 · Animal Farm · Rich Dad Poor Dad")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["citations"]:
            st.expander(f"📎 {len(msg['citations'])} source(s) cited")
            for c in msg["citations"]:
                st.markdown(f"**[{c['ref']}]** `{c['source']}` · `{c['chunk_id']}` · score: {c['score']}")
                st.caption(c["snippet"])

# Chat input
if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching & generating..."):
            result = generate(prompt, top_k=3)

        st.markdown(result["answer"])
        if result["citations"]:
            st.expander(f"📎 {len(result['citations'])} source(s) cited")
            for c in result["citations"]:
                st.markdown(f"**[{c['ref']}]** `{c['source']}` · `{c['chunk_id']}` · score: {c['score']}")
                st.caption(c["snippet"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "citations": result["citations"]
    })   