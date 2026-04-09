# AI Knowledge Vault

**AI Knowledge Vault** is an AI-powered tool that allows users to **upload documents** (PDF, DOCX, PPTX, Excel, TXT) and perform **summarization** or **question answering (Q&A)** using **large language models (LLMs)**, **embeddings**, and **semantic search**. This project was developed as a **graduation project** by Arwa Muhammed.

---

## Features

- Upload multiple document types: PDF, DOCX, PPTX, XLS/XLSX, TXT
- Summarize content across all uploaded documents
- Ask questions and get answers based on document context (Q&A)
- Automatic text chunking for improved LLM performance
- Semantic search using embeddings and FAISS
- Download results as PDF reports
- Logs all interactions with timestamps and metadata

---

## Technologies Used

- **Programming Language:** Python
- **LLM Integration:** LangChain, ChatGoogleGenerativeAI (Gemini 1.5)
- **Embeddings & Vector Search:** HuggingFace Embeddings, FAISS
- **Text Processing:** PyPDF2, python-docx, python-pptx, pandas
- **Web Interface:** Streamlit
- **PDF Export:** FPDF
- **Utilities:** Tenacity (retry logic), Logging, Environment Variables  