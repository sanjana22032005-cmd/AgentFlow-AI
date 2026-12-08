from agentic_chatbot_tool_backend import chatbot, get_all_threads
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
import streamlit as st
import uuid 

def extract_text_content(content) -> str:
    """Normalize string or Gemini content-block list into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return str(content)


# Generate a unique thread ID for each new conversation
def generate_thread_id():
    return str(uuid.uuid4())



# Add a new thread ID to the conversation list
def add_thread(thread_id):

    # Prevent the same thread from being added multiple times
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

    

# Create a completely new chat conversation
def reset_chat():

    # Generate and assign a new thread ID
    st.session_state["thread_id"] = generate_thread_id()

    # Clear the current chat messages from the UI
    st.session_state["message_history"] = []

    # Add the new thread to the conversation list
    add_thread(st.session_state["thread_id"])



# Load a previous conversation from the LangGraph checkpointer
def load_conversation(thread_id):

    # Get the saved state for the selected thread
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    # Return saved messages
    # Return an empty list if no messages are available
    return state.values.get("messages", [])



# Display the main application title
st.title("Agentic Chatbot with LangGraph")


# Create message_history when the app runs for the first time
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Create a thread ID when the app runs for the first time
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


# Create a list for storing all conversation thread IDs
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()



# Add the current thread to the conversation list
add_thread(st.session_state["thread_id"])


# ========================= Sidebar threading feature =========================

# Display the sidebar title
st.sidebar.title("My Conversations")


# Create a button for starting a new conversation
if st.sidebar.button("New Chat"):

    # Reset the current chat and create a new thread
    reset_chat()

    # Rerun the Streamlit app to update the interface
    st.rerun()




# Display all conversation threads in reverse order
# This shows the newest conversation first
for thread_id in st.session_state["chat_threads"][::-1]:

    # Create one sidebar button for every conversation
    if st.sidebar.button(
        str(thread_id),
        key=thread_id
    ):

        # Set the selected thread as the current thread
        st.session_state["thread_id"] = thread_id

        # Load the messages saved under the selected thread
        messages = load_conversation(thread_id)

        # Temporary list for converting LangChain messages
        # into Streamlit's required message format
        temp_messages = []


        # Loop through all saved messages
        for message in messages:

            # Check whether the message was sent by the user
            if isinstance(message, HumanMessage):
                role = "user"

            # Check whether the message was sent by the AI
            elif isinstance(message, AIMessage):
                role = "assistant"

            # Ignore other message types, such as ToolMessage
            else:
                continue


            text_content = extract_text_content(message.content)
            if not text_content:
                continue

            # Convert the LangChain message into a dictionary
            temp_messages.append({
                "role": role,
                "content": text_content
            })


        # Replace the current UI history with the selected conversation
        st.session_state["message_history"] = temp_messages

        # Rerun the application to display the loaded messages
        st.rerun()



# ========================= Main chat interface =========================

# Display all messages from the currently selected conversation
for message in st.session_state["message_history"]:

    # Create either a user chat bubble or assistant chat bubble
    with st.chat_message(message["role"]):

        # Display the message content
        st.markdown(message["content"])



# Create the chat input box
user_input = st.chat_input("Type here")


# Run this block after the user submits a message
if user_input:

    # Save the user's message in Streamlit session state
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })


    # Display the user's message in the chat interface
    with st.chat_message("user"):
        st.markdown(user_input)


    # Pass the current thread ID to LangGraph
    # LangGraph uses this ID to save and retrieve conversation memory

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_trace",
    }



    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None, "tools": []}

        def _update_tool_status(label: str, state: str = "running"):
            if status_holder["box"] is None:
                status_holder["box"] = st.status(label, state=state, expanded=True)
            else:
                status_holder["box"].update(label=label, state=state, expanded=True)

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Detect tool invocation as soon as AIMessage emits tool_calls / tool_call_chunks
                if isinstance(message_chunk, AIMessage):
                    started_tools = []
                    for tc in (getattr(message_chunk, "tool_calls", None) or []):
                        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                        if name:
                            started_tools.append(name)
                    for tcc in (getattr(message_chunk, "tool_call_chunks", None) or []):
                        name = tcc.get("name") if isinstance(tcc, dict) else getattr(tcc, "name", None)
                        if name:
                            started_tools.append(name)

                    for tool_name in started_tools:
                        if tool_name not in status_holder["tools"]:
                            status_holder["tools"].append(tool_name)
                        _update_tool_status(f"🔧 Running `{tool_name}` …", state="running")

                    text_chunk = extract_text_content(message_chunk.content)
                    if text_chunk:
                        yield text_chunk

                # Update status when tool execution completes and returns ToolMessage
                elif isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool") or "tool"
                    if tool_name not in status_holder["tools"]:
                        status_holder["tools"].append(tool_name)
                    _update_tool_status(f"🔧 Completed `{tool_name}` …", state="running")

        ai_message = ""
        stream_failed = False
        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as error:
            stream_failed = True
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="❌ Tool/response error", state="error", expanded=False
                )
            st.error(f"Response generation failed: {error}")

        # Finalize only if a tool was actually used and streaming succeeded
        if status_holder["box"] is not None and not stream_failed:
            used_list = ", ".join(f"`{t}`" for t in status_holder["tools"])
            done_label = f"✅ Finished {used_list}" if used_list else "✅ Tool finished"
            status_holder["box"].update(
                label=done_label, state="complete", expanded=False
            )


    # Save the complete assistant response in Streamlit session state
    if ai_message:
        st.session_state["message_history"].append({
            "role": "assistant",
            "content": ai_message
        })