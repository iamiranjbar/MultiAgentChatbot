from typing import List, Dict
from configs import INFERENCE_MODEL
from llm import ollama_chat

class Reasoner:
    def __init__(self, model=INFERENCE_MODEL):
        """
        Initialize the Reasoner with the model to use for generating answers.
        
        :param model: The model to use for generating responses.
        """
        self.model = model
    
    def reason(self, query: str, passages: List[Dict]) -> Dict:
        """
        Given a query and retrieved passages, generate an answer using the model.
        
        :param query: The user query.
        :param passages: The top-k passages retrieved by the retriever.
        :return: A dictionary with 'answer' and 'sources' (citation information).
        """
    
        context = "\n".join([f"Passage {i+1}: {p['text']}" for i, p in enumerate(passages)])
        prompt = f"Question: {query}\n\n" + \
                f"Context:\n{context}\n\n" + \
                "Answer the question based on the context and cite sources."

        answer = ollama_chat(self.model, [{"role": "user", "content": prompt}])
        sources = [f"Document {p['source']}" for p in passages]
        return {"answer": answer.strip(), "sources": sources}
