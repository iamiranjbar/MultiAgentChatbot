# TODO: How to share queues between modules without circular dependency?
import queue

QUEUES = {
        "user": queue.Queue(),
        "retriever": queue.Queue(),
        "reasoner": queue.Queue()
    }

def dispatch(message):
    """
    Sends a message to the correct agent's queue based on the 'to' field.
    """
    recipient = message.get("to")
    if recipient in QUEUES:
        QUEUES[recipient].put(message)
    else:
        print(f"[Dispatcher] Unknown recipient: {recipient}")
