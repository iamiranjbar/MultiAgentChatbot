import faiss
import sqlite3
import threading
import queue
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from configs import DB_PATH
from dispatch import dispatch

class RetrieverAgent(threading.Thread):
    def __init__(self, faiss_index_path: str, queue = queue.Queue, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the Retriever with a FAISS index and SentenceTransformer model.
        
        :param faiss_index_path: Path to the saved FAISS index file.
        :param model_name: The SentenceTransformer model to use for embeddings (default: 'all-MiniLM-L6-v2').
        """
        super().__init__()
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(faiss_index_path)
        self.queue = queue

    # TODO: Can be optimize to fetch in group
    def get_passage_from_index(self, index: int) -> str:
        """
        Fetch the passage from a database using its index.
        
        :param index: The index of the passage in the database.
        :return: The text of the passage from the database.
        """
        connection = sqlite3.connect(DB_PATH)
        cursor = connection.cursor()
        cursor.execute("SELECT passage_text FROM documents WHERE id=?", (f"{index+1}",))
        result = cursor.fetchall()
        connection.close()
        return result[0][0] if result else "Unknown passage"

    def retrieve(self, query: str, k: int = 4) -> List[Dict]:
        """
        Retrieve the top-k passages for a given query.
        
        :param query: The query string to search for.
        :param k: Number of top documents to return.
        :return: A list of dictionaries containing the text, source, and score.
        """

        query_embedding = self.model.encode([query])
        retrived_distance, retrived_indices = self.index.search(np.array(query_embedding).astype(np.float32), k)
        results = []
        for i, idx in enumerate(retrived_indices[0]):
            score = retrived_distance[0][i]
            passage = self.get_passage_from_index(idx)
            results.append({
                "text": passage,
                "source": f"Document {idx}",
                "score": score,
            })
        return results
    
    def run(self):
        while True:
            message = self.queue.get()
            print(f"[Retriever] Received message: {message}")
            if message["type"] == "terminate":
                break

            if message["to"] == "retriever":
                print(f"[Retriever] Received query: {message['content']}")
                docs = self.retrieve(message["content"])
                # Send retrieved docs to Reasoner
                response = {
                    "from": "retriever",
                    "to": "reasoner",
                    "type": "response",
                    "query": message["content"],
                    "content": docs,
                }
                dispatch(response)
            self.queue.task_done()

