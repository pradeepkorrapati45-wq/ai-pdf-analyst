import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException

from utils.pdf_reader import extract_text_from_pdf
from utils.chunker import chunk_text
from utils.embeddings import get_embeddings
from utils.vector_store import create_faiss_index, save_faiss_index
from utils.vector_store import load_faiss_index, search_index
from openai import OpenAI
import numpy as np
import os
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # allow all origins (you can restrict later)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))



# Directories to store uploaded PDFs and vector indexes
UPLOAD_DIR = "uploaded_pdfs"
VECTOR_DIR = "vector_stores"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)


@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    # Validate file
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    # Create unique file ID
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.pdf")

    # Save PDF file
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # -----------------------------
    # STEP 1: Extract text
    # -----------------------------
    try:
        extracted_text = extract_text_from_pdf(file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {str(e)}")

    if not extracted_text.strip():
        raise HTTPException(status_code=500, detail="No readable text found in PDF.")

    # -----------------------------
    # STEP 2: Chunk the text
    # -----------------------------
    chunks = chunk_text(extracted_text, max_tokens=400)

    if len(chunks) == 0:
        raise HTTPException(status_code=500, detail="Failed to chunk the PDF text.")

    # -----------------------------
    # STEP 3: Create embeddings
    # -----------------------------
    try:
        embeddings = get_embeddings(chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

    # -----------------------------
    # STEP 4: Create FAISS index
    # -----------------------------
    index = create_faiss_index(embeddings)

    # -----------------------------
    # STEP 5: Save FAISS index
    # -----------------------------
    try:
        save_faiss_index(index, file_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save FAISS index: {str(e)}")

    # -----------------------------
    # FINAL RESPONSE
    # -----------------------------
    return {
        "file_id": file_id,
        "message": "PDF processed successfully. Text extracted, chunked, embedded, and stored.",
        "num_chunks": len(chunks),
        "embedding_dimension": len(embeddings[0])
    }

@app.post("/ask")
async def ask_question(file_id: str, question: str):
    """
    Given a file_id and a question, retrieve the most relevant chunks
    and use an LLM to answer the question.
    """

    # --- Load FAISS index ---
    try:
        index = load_faiss_index(file_id)
    except:
        raise HTTPException(status_code=404, detail="Index for this file_id not found.")

    # --- Create embedding for the question ---
    try:
        query_emb = client.embeddings.create(
            model="text-embedding-3-small",
            input=question
        ).data[0].embedding
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to embed question: {str(e)}")

    # --- Search the FAISS index for closest chunks ---
    distances, indices = search_index(index, query_emb, top_k=3)

    # --- Load the actual text chunks ---
    # We need to re-chunk the PDF text so that we can fetch the matching chunks
    pdf_path = os.path.join(UPLOAD_DIR, f"{file_id}.pdf")
    full_text = extract_text_from_pdf(pdf_path)
    all_chunks = chunk_text(full_text)

    retrieved_chunks = [all_chunks[i] for i in indices[0] if i < len(all_chunks)]

    context = "\n\n".join(retrieved_chunks)

    # --- Build the LLM prompt ---
    prompt = f"""
You are an AI assistant. Use ONLY the context below to answer the question.

CONTEXT:
{context}

QUESTION:
{question}

If the answer is not in the context, say "The PDF does not contain this information."
"""

    # --- Call LLM ---
    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = completion.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return {
        "answer": answer,
        "used_chunks": retrieved_chunks
    }
