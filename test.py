from agentic_chatbot_backend import chatbot
from langchain_core.messages import AIMessage, HumanMessage


def extract_text_content(content) -> str:
    """Normalize string or Gemini content-block list into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) and block.get("type") == "text"
            else (block if isinstance(block, str) else "")
            for block in content
        )
    return str(content)


CONFIG = {'configurable': {'thread_id': 'thread-1'}}

if __name__ == "__main__":
    for message_chunk, metadata in chatbot.stream(
        {'messages': [HumanMessage(content="Generate a blog about Machine learning")]},
        config=CONFIG,
        stream_mode='messages',
    ):
        if isinstance(message_chunk, AIMessage):
            text_chunk = extract_text_content(message_chunk.content)
            if text_chunk:
                print(text_chunk, end="", flush=True)
    print()

