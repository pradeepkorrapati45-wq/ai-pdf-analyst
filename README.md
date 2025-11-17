🚀 AI PDF Analyst — Ask Questions About Any PDF Using RAG + FastAPI + OpenAI

Transform any PDF into an interactive, intelligent document you can chat with.

Upload a PDF → Ask questions → Get accurate answers based on real content, powered by FastAPI, FAISS, OpenAI embeddings, and RAG (Retrieval-Augmented Generation).



🌟 Project Overview

AI PDF Analyst is a full-stack AI application that allows users to:

✔ Upload any PDF
✔ Automatically extract and chunk the text
✔ Generate embeddings using OpenAI
✔ Store them in a FAISS vector index
✔ Ask natural-language questions about the PDF
✔ Receive accurate answers grounded ONLY in the PDF content

This is a complete end-to-end RAG pipeline, built from scratch.


✨ Key Features
🔹 1. PDF Upload + Extraction

Reads and extracts text using pdfplumber

🔹 2. Smart Chunking

Splits text into token-friendly chunks

Uses tiktoken for accurate token counting

🔹 3. Embeddings + Vector Database

Generates embeddings using OpenAI

Stores all vectors in FAISS for fast similarity search

🔹 4. Ask Questions About the PDF

Query endpoint uses RAG:

Embed the user's question

Retrieve top-k similar chunks from FAISS

Send context + question to LLM

Return grounded, reliable answers

🔹 5. Simple Frontend

Built with HTML + CSS + JavaScript

Uses fetch() to communicate with FastAPI backend

Provides a clean, minimal UI



📁 Project Structure
ai-pdf-analyst/
│
├── main.py                     # FastAPI backend
├── requirements.txt
├── .env                        # API keys
│
├── utils/
│   ├── pdf_reader.py          # Extract text from PDF
│   ├── chunker.py             # Chunk text using token counts
│   ├── embeddings.py          # Get OpenAI embeddings
│   ├── vector_store.py        # FAISS save/load/search
│
├── uploaded_pdfs/             # Stores uploaded PDFs
├── vector_stores/             # Stores FAISS indexes
│
└── frontend/
    └── index.html             # Simple UI


⚙️ How to Run Locally
1. Clone the repo
git clone https://github.com/<your-username>/ai-pdf-analyst.git
cd ai-pdf-analyst

2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

3. Install dependencies
pip install -r requirements.txt

4. Add your OpenAI API Key

Create .env:

OPENAI_API_KEY=your_key_here

5. Start FastAPI backend
uvicorn main:app --reload

6. Start Frontend
cd frontend
python -m http.server 5500


Then open:

👉 http://127.0.0.1:5500/index.html

🧪 API Endpoints
POST /upload_pdf

Upload and process a PDF
Returns:

file_id

number of chunks

embedding dimensions

POST /ask

Ask any question about the PDF
Requires:

file_id

question

Returns:

AI-generated answer

chunks used

🚀 Future Enhancements

Add authentication / user accounts

Support multiple documents per user

Improve UI with React + Tailwind

Add full conversation history

Support DOCX, TXT, web URLs

Deploy backend + frontend on Render / Vercel

🧑‍💻 Author

Bhanu Sai Pradeep Korrapati
Data Engineer | Machine Learning Enthusiast | AI Builder

⭐ If you like this project — Give the repo a star!
