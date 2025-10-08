from retriever import RetrieverAgent
from reasoner import ReasonerAgent
from configs import FAISS_INDEX_PATH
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
        message = QUEUES["user"].get()
        # print(f"[Controller] Received message: {message}")
        if message["to"] == "user":
            print(f"\n[User Received Answer]:\n{message['content']}")
            break
        QUEUES["user"].task_done()
    
    dispatch({"type": "terminate", "to": "retriever"})
    dispatch({"type": "terminate", "to": "reasoner"})

    retriever.join()
    reasoner.join()

    print("\n✅ Multi-agent RAG system test complete!")

# TODO: Implement ack mechansim + Retry and Dead Letter Queue
# TODO: Add message Ids and set for tracking them
if __name__ == "__main__":
    # query = "What is the difference between single-step and multi-step agents?"
    while True:
        query = input("Please enter your query:\n")
        run(query)
