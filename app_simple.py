from agentic_chatbot_backend import chatbot 
from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st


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


st.title("Agentic Chatbot with LangGraph")

CONFIG = {'configurable': {'thread_id': 'thread-1'}}


if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []



# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])



user_input = st.chat_input('Type here')

if user_input:
    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)
    

    # first add the message to message_history
    with st.chat_message('assistant'):
        ai_message = ""
        try:
            ai_message = st.write_stream(
                extract_text_content(message_chunk.content)
                for message_chunk, metadata in chatbot.stream(
                    {'messages': [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode='messages'
                )
                if isinstance(message_chunk, AIMessage)
                and extract_text_content(message_chunk.content)
            )
        except Exception as error:
            st.error(f"Response generation failed: {error}")

    if ai_message:
        st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

