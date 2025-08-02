import streamlit as st
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import T5Tokenizer, T5ForConditionalGeneration

# --- Load Vector DB ---
with open("vectordb/chunk_texts.pkl", "rb") as f:
    chunk_texts = pickle.load(f)

index = faiss.read_index("vectordb/index.faiss")

# --- Load Embedding & LLM Models ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")

# --- Helper Functions ---
def retrieve_top_k_chunks(question, k=1):
    embedding = embedder.encode([question])
    _, indices = index.search(np.array(embedding).astype("float32"), k)
    return [chunk_texts[i] for i in indices[0]]

def build_prompt(context_chunks, question):
    context = "\n\n".join(context_chunks)
    return f"""
You are a helpful AI assistant. Use the context below to answer the question. Do not make up information.

CONTEXT:
{context}

QUESTION:
{question}

Answer:
"""

def generate_answer(question):
    top_chunks = retrieve_top_k_chunks(question, k=1)
    prompt = build_prompt(top_chunks, question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_new_tokens=300)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer, top_chunks

# --- Streamlit UI ---
st.set_page_config(page_title="eBay Policy Chatbot", layout="wide")
st.title("📘 eBay Training Document Chatbot")

question = st.text_input("Ask a question based on the training document:")

if question:
    with st.spinner("Thinking..."):
        answer, context = generate_answer(question)
        st.markdown("### 💬 Answer:")
        st.success(answer)

        with st.expander("📚 Retrieved Context"):
            for i, chunk in enumerate(context, 1):
                st.markdown(f"**Chunk {i}:**\n```\n{chunk.strip()}\n```")
