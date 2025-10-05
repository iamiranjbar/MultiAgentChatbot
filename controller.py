from retriever import RetrieverAgent
from reasoner import ReasonerAgent
from configs import FAISS_INDEX_PATH, MODEL_NAME, INFERENCE_MODEL
from dispatch import dispatch, QUEUES

def run(query: str) -> dict:
    retriever = RetrieverAgent(FAISS_INDEX_PATH, QUEUES["retriever"])
    reasoner = ReasonerAgent(QUEUES["reasoner"])

    retriever.start()
    reasoner.start()

    user_query = {
        "from": "user",
        "to": "retriever",
        "type": "request",
        "content": query,
    }
    dispatch(user_query)

    while True:
        response = QUEUES["user"].get()
        print(f"[Controller] Received response: {response}")
        if response["to"] == "user":
            print(f"\n[User Received Answer]:\n{response['content']}")
            break
        QUEUES["user"].task_done()
    dispatch({"type": "terminate", "to": "retriever"})
    dispatch({"type": "terminate", "to": "reasoner"})

    retriever.join()
    reasoner.join()

    print("\n✅ Multi-agent RAG system test complete!")
    # TODO: FAISS Index
    # TODO: DB and History
    # TODO: Get input from user and loop
    # TODO: Clean logging

if __name__ == "__main__":
    query = "What is the difference between single-step and multi-step agents?"
    run(query)
