
import streamlit as st

def display_chat_history():
    """Show chat history across both modes."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

def handle_user_input(response_func):
    """
    Handles user input and appends responses.
    `response_func(prompt)` should return a string.
    Works for both General Chat & PDF Q&A.
    """
    user_input = st.chat_input("Ask me anything...")
    if not user_input:
        return

    # Display + store user message
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Get response from selected mode
    try:
        response = response_func(user_input)
    except Exception as e:
        response = f"⚠️ Error: {str(e)}"

    # Display + store assistant response
    st.chat_message("assistant").markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

def download_chat_history():
    """Download chat history as a text file."""
    if st.session_state.get("messages"):
        content = "\n\n".join(
            [f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages]
        )
        st.download_button(
            "💾 Download Chat History",
            content,
            file_name="chat_history.txt",
            mime="text/plain"
        )

