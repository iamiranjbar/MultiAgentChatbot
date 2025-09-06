import os
import faiss
import sqlite3
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer
from configs import FAISS_INDEX_PATH, FILES_TO_INDEX_PATH, DB_PATH

# TODO: Add chunking
# TODO: Implement a DB class
def init_db(db_path=DB_PATH):
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT,
        passage_text TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    connection.commit()
    connection.close()

def save_to_db(title, passage_text, db_path=DB_PATH):
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.execute(
        "INSERT INTO documents (title, passage_text, created_at) VALUES (?, ?, ?)",
        (title, passage_text, datetime.now())
    )
    connection.commit()
    connection.close()

def _load_txt_files(directory):
        """
        Read all .txt files in the directory and return the file contents.
        :param directory: Path to the directory containing .txt files.
        :return: List of text content from all the files.
        """

        texts = []
        for filename in os.listdir(directory):
            if filename.endswith(".txt"):
                file_path = os.path.join(directory, filename)
                with open(file_path, 'r', encoding='utf-8') as file:
                    texts.append(file.read())
        return texts

# TODO: Make read texts one time
def add_texts_to_db(texts_directory, db_path=DB_PATH):
    texts = _load_txt_files(texts_directory)
    for i, doc_text in enumerate(texts):
        save_to_db(title=f"Document {i+1}", passage_text=doc_text)

class FAISSIndexer:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """
        Initialize the FAISS indexer with a SentenceTransformer model.
        :param model_name: The name of the SentenceTransformer model to use.
        """

        self.model = SentenceTransformer(model_name)
        self.index = None
    
    def build_index(self, directory):
        """
        Build the FAISS index from text files in the directory.
        :param directory: Directory where .txt files are stored.
        :param k: Number of top results to retrieve in the future search.
        """

        texts = _load_txt_files(directory)
        embeddings = self.model.encode(texts)
        embeddings = np.array(embeddings).astype(np.float32)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        print(f"Indexed {len(texts)} documenets.")

        faiss.write_index(self.index, FAISS_INDEX_PATH)
        print(f"FAISS index saved as {FAISS_INDEX_PATH}")

    def search(self, query, top_k=5):
        """
        Search the FAISS index using a query.
        :param query: The query string.
        :param top_k: Number of top results to retrieve.
        :return: Top-k most relevant documents based on the query.
        """
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype(np.float32)
        
        distances, indices = self.index.search(query_embedding, top_k)
    
        return distances, indices


if __name__ == "__main__":
    init_db()
    faiss_indexer = FAISSIndexer()
    faiss_indexer.build_index(FILES_TO_INDEX_PATH)
    add_texts_to_db(FILES_TO_INDEX_PATH)
    query = "What is FAISS?"
    distances, indices = faiss_indexer.search(query, top_k=3)
    print(f"Search results for '{query}':")
    for i, idx in enumerate(indices[0]):
        print(f"Document {idx}: {distances[0][i]} distance")
