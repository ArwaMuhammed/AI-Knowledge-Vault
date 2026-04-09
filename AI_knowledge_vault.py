import os
import io
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.chains.summarize import load_summarize_chain
import logging
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_exponential
import time
from fpdf import FPDF
from PyPDF2 import PdfReader
import docx
import pptx
import pandas as pd
from langchain.schema import Document
import streamlit as st

gemini_api_key=os.getenv("GEMINI_API_KEY")
print("GEMINI API KEY:", gemini_api_key)


def init_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        api_key=gemini_api_key,
        temperature=0.2,
    )

def split_data(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(docs)

def insert_into_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever()

def qa_prompt():
    return PromptTemplate(
        template="""
You are a helpful assistant. Use the context below to answer the question.
If the answer is not in the context, say you don't know and this is not mentioned in provided documents.

Context: {context}
Question: {question}
Answer:
""",
        input_variables=["context", "question"],
    )

@retry(reraise=True, stop=stop_after_attempt(6), wait=wait_exponential(multiplier=1, min=2, max=10))
def run_summary_chain(llm, chunks):
    summary_chain = load_summarize_chain(llm, chain_type="map_reduce")
    return summary_chain.run(chunks)

@retry(reraise=True, stop=stop_after_attempt(6), wait=wait_exponential(multiplier=1, min=2, max=10))
def run_qa_chain(llm, retriever, prompt, question):
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
    )
    return qa_chain.run({"query": question})

logging.basicConfig(filename="../llm.log", level=logging.INFO)

def log_interaction(query, response, metadata=None):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "response": response,
        "metadata": metadata or {}
    }
    logging.info(str(log_entry))

def create_pdf(content):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, content)
    pdf_buffer = io.BytesIO()
    pdf.output(pdf_buffer)
    pdf_buffer.seek(0)
    return pdf_buffer

def load_documents(files):
    docs = []
    for uploaded_file in files:
        ext = uploaded_file.name.split(".")[-1].lower()

        if ext == "pdf":
            pdf_reader = PdfReader(uploaded_file)
            text = "\n".join([page.extract_text() for page in pdf_reader.pages if page.extract_text()])
        elif ext == "docx":
            doc = docx.Document(uploaded_file)
            text = "\n".join([para.text for para in doc.paragraphs])
        elif ext == "pptx":
            pres = pptx.Presentation(uploaded_file)
            text = "\n".join([shape.text for slide in pres.slides for shape in slide.shapes if hasattr(shape, "text")])
        elif ext in ["xls", "xlsx"]:
            df = pd.read_excel(uploaded_file)
            text = df.to_string()
        elif ext == "txt":
            text = uploaded_file.read().decode("utf-8")
        else:
            text = ""

        if text.strip():
            docs.append(Document(page_content=text, metadata={"source": uploaded_file.name}))

    return docs

def process_request(files, mode, question=None):
    start_time = time.time()
    #initializations
    llm = init_llm()
    #take input
    docs = load_documents(files)
    if not docs:
        return {"error": "No readable content extracted from files."}
    chunks=split_data(docs)
    retriever = insert_into_vectorstore(chunks)
    if mode == "qa":
        prompt = qa_prompt()
        response = run_qa_chain(llm, retriever, prompt, question)
        duration = time.time() - start_time
        log_interaction(question, response, {"task": "QA", "latency": duration})
        return {"task": "QA", "question": question, "answer": response, "latency": duration}
    else:
        response = run_summary_chain(llm, chunks)
        duration = time.time() - start_time
        log_interaction("summarize_request", response, {"task": "summarize", "latency": duration})
        return {"task": "summarize", "answer": response, "latency": duration}

def main():
    st.set_page_config(page_title="AI Knowledge Vault", layout="wide")
    st.title("🤖 AI Knowledge Vault")
    st.markdown("Upload documents (PDF, DOCX, PPTX, Excel, TXT) and run **Q&A or Summarization**")

    uploaded_files = st.file_uploader("Upload your documents", type=["pdf","docx","pptx","xls","xlsx","txt"], accept_multiple_files=True)

    choice = st.radio("Choose Task", ["Summarize", "Q&A"])
    query = None
    if choice == "Q&A":
        query = st.text_input("Enter your question")

    if st.button("Run"):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        elif choice == "Q&A" and not query.strip():
            st.warning("Please enter a question for Q&A.")
        else:
            with st.spinner("Processing..."):
                result = process_request(uploaded_files, "qa" if choice == "Q&A" else "summarize", question=query)

            if "error" in result:
                st.error(result["error"])
            else:
                st.subheader("Result")
                st.json(result)

                pdf_bytes = create_pdf(str(result))
                st.download_button(
                    label="Download Result as PDF",
                    data=pdf_bytes,
                    file_name="Report.pdf",
                    mime="application/pdf"
                )

main()