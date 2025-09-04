"""
StudyMate - Hugging Face PDF Q&A + Summarization + Q&A Generation
Final Version with Working Summary
"""

import subprocess
import sys
import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# ----------------------------
# CSS Styling
# ----------------------------
def add_custom_style():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(to right, #e0f7fa, #e1bee7);
            font-family: 'Segoe UI', sans-serif;
        }
        h1 {
            color: #4a148c;
            text-align: center;
            font-weight: bold;
        }
        h2, h3 {
            color: #006064;
        }
        .stTextInput > div > div > input {
            border: 2px solid #6a1b9a;
            border-radius: 8px;
        }
        .stMarkdown {
            background: #ffffffb3;
            padding: 10px;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ----------------------------
# Install missing packages
# ----------------------------
def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

required_packages = [
    "streamlit", "PyMuPDF", "sentence-transformers",
    "faiss-cpu", "transformers", "torch", "numpy", "sentencepiece"
]

for package in required_packages:
    try:
        __import__(package if package != "faiss-cpu" else "faiss")
    except ImportError:
        install(package)

# ----------------------------
# PDF Extraction
# ----------------------------
def extract_text_from_pdfs(uploaded_files):
    text = ""
    for pdf_file in uploaded_files:
        pdf_file.seek(0)
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        for page in doc:
            text += page.get_text()
    return text

# ----------------------------
# Chunking
# ----------------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks

# ----------------------------
# Build FAISS index
# ----------------------------
@st.cache_resource
def build_faiss_index(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings, dtype='float32'))
    return index, model, embeddings

# ----------------------------
# Search chunks
# ----------------------------
def search_chunks(query, index, model, chunks, embeddings, top_k=3):
    q_emb = model.encode([query])
    top_k = min(top_k, len(chunks))  # prevent index errors
    distances, indices = index.search(np.array(q_emb, dtype='float32'), top_k)
    results = [chunks[i] for i in indices[0] if i < len(chunks)]
    return results

# ----------------------------
# Pipelines
# ----------------------------
@st.cache_resource
def get_qa_pipeline():
    return pipeline("text2text-generation", model="google/flan-t5-small")

@st.cache_resource
def get_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

@st.cache_resource
def get_qa_extractor():
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

# ----------------------------
# Generate Answer
# ----------------------------
def generate_answer(query, relevant_chunks, qa_pipeline):
    context = " ".join(relevant_chunks)
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    result = qa_pipeline(prompt, max_length=200)
    return result[0]['generated_text']

# ----------------------------
# Summarization (fixed for long text)
# ----------------------------
def summarize_text(text, summarizer, max_length=200, min_length=50, chunk_size=800):
    words = text.split()
    summaries = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) == 0:
            continue
        try:
            summary = summarizer(
                chunk,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )[0]['summary_text']
            summaries.append(summary)
        except Exception as e:
            summaries.append(f"[Error summarizing chunk: {e}]")

    return " ".join(summaries)

# ----------------------------
# Generate Q&A pairs
# ----------------------------
def generate_qa_pairs(text, qg_pipeline, qa_pipeline, num_qas=5):
    qa_pairs = []
    chunks = chunk_text(text, chunk_size=150)
    chunks = chunks[:num_qas] if len(chunks) >= num_qas else chunks

    for i, chunk in enumerate(chunks):
        q_prompt = f"Generate one clear question from the following text:\n{chunk}"
        q_out = qg_pipeline(q_prompt, max_length=128, num_return_sequences=1)
        question = q_out[0]['generated_text'].strip()

        try:
            ans = qa_pipeline(question=question, context=chunk)
            answer = ans['answer']
        except:
            answer = "No valid answer found."

        qa_pairs.append((f"Q{i+1}: {question}", f"A{i+1}: {answer}"))

    return qa_pairs

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="StudyMate - PDF Q&A", layout="wide")
add_custom_style()

st.image("https://img.icons8.com/clouds/452/books.png", width=120)
st.markdown("<h1>📚 StudyMate</h1>", unsafe_allow_html=True)
st.markdown("<h3>Your AI-powered Study Assistant</h3>", unsafe_allow_html=True)

uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    st.success(f"{len(uploaded_files)} PDF(s) uploaded successfully!")
    all_text = extract_text_from_pdfs(uploaded_files)

    if not all_text.strip():
        st.error("No text could be extracted from the PDFs. Please check the file(s).")
    else:
        chunks = chunk_text(all_text)
        index, embed_model, embeddings = build_faiss_index(chunks)
        qa_pipeline = get_qa_pipeline()
        summarizer = get_summarizer()
        qa_extractor = get_qa_extractor()

        # Ask Question
        query = st.text_input("Ask a question about your PDF(s):")
        if st.button("Ask"):
            if query:
                relevant_chunks = search_chunks(query, index, embed_model, chunks, embeddings)
                answer = generate_answer(query, relevant_chunks, qa_pipeline)
                st.subheader("Answer:")
                st.write(answer)

        # Summarize
        if st.button("Summarize"):
            st.subheader("Summary:")
            summary = summarize_text(all_text, summarizer)
            st.write(summary)

        # Q&A Pairs
        if st.button("Generate Q&A"):
            st.subheader("Generated Question-Answer Pairs:")
            qa_pairs = generate_qa_pairs(all_text, qa_pipeline, qa_extractor, num_qas=5)
            for q, a in qa_pairs:
                st.markdown(f"**{q}**")
                st.markdown(f"👉 {a}")
                st.write("---")
