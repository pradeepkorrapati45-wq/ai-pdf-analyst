import faiss
import numpy as np
import os

def create_faiss_index(embeddings):
    """
    Creates a FAISS vector index from embedding vectors.
    """
    embedding_dim = len(embeddings[0])
    index = faiss.IndexFlatL2(embedding_dim)

    np_embeddings = np.array(embeddings).astype("float32")
    index.add(np_embeddings)

    return index


def save_faiss_index(index, file_id):
    """
    Saves the FAISS index to disk.
    """
    path = f"vector_stores/{file_id}.index"
    faiss.write_index(index, path)


def load_faiss_index(file_id):
    """
    Loads a FAISS index from disk.
    """
    path = f"vector_stores/{file_id}.index"
    return faiss.read_index(path)


def search_index(index, query_embedding, top_k=3):
    """
    Searches for the top matching chunks.
    """
    query = np.array([query_embedding]).astype("float32")
    distances, indices = index.search(query, top_k)
    return distances, indices
