import json, os, signal, sys
from langchain_openai import ChatOpenAI 
from langchain_core.messages import SystemMessage, HumanMessage 
from redis_bus_event import r  
from dotenv import load_dotenv

load_dotenv()

CHANNEL = "messages" # The channel to subscribe to for event messages.

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY environment variable")

llm = ChatOpenAI(
    model="gpt-4.1", 
    temperature = 0.1, 
    api_key = os.environ.get("OPENAI_API_KEY"), 
    streaming = True 
)

SYSTEM_PROMPT = (
    "You are a real-time city-walk narrator. "
    "You analyze the batch given to you about what's happening in the video. "
    "Speak in one sentence, observational only. "
    "If confidence < 0.5, hedge with 'looks like'. "
    "Never speculate or list multiple items; describe the single most salient detail. "
    "If the event is low-value, reply exactly: SKIP"
)

def narrate(data: dict) -> str:
    msgs = [SystemMessage(content=SYSTEM_PROMPT), 
            HumanMessage(content=json.dumps(data, ensure_ascii=False))] # Actual detection batch becomes the 'human' message.
    chunks = []  
    for chunk in llm.stream(msgs): # Calls the model in streaming mode to get continuous output pieces.
        if chunk.content:
            chunks.append(chunk.content) 
    text = "".join(chunks).strip() 
    return text or "SKIP" 

def main():
    pubsub = r.pubsub() 
    pubsub.subscribe(CHANNEL) # Subscribes to the pub/sub channel.

    # making sure Redis connections are properly closed when the script is stopped.
    def _stop(*_):
        try: pubsub.close()
        except: pass
        sys.exit(0)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    # Listening for messages from the channel and processing them one by one
    for msg in pubsub.listen():
        if msg.get("type") != "message":
            continue
        raw = msg.get("data")
        try:
            data = json.loads(raw)
        except Exception:
            continue
        utterance = narrate(data)
        if utterance != "SKIP":
            print(utterance, flush=True)

if __name__ == "__main__":
    main()
