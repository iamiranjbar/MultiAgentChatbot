from retriever import Retriever
from reasoner import Reasoner
from configs import FAISS_INDEX_PATH, MODEL_NAME, INFERENCE_MODEL

def run(query: str) -> dict:
    retriever = Retriever(FAISS_INDEX_PATH, MODEL_NAME)
    reasoner = Reasoner(INFERENCE_MODEL)

    passages = retriever.retrieve(query, k=4)
    answer = reasoner.reason(query, passages)
    return answer

if __name__ == "__main__":
    query = "What is the difference between single-step and multi-step agents?"
    result = run(query)
    print(f"Answer: {result['answer']}")
    print(f"Sources: {result['sources']}")
