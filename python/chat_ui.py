import streamlit as st
import requests

# FastAPI Backend URL
API_URL = "http://backend:8000/api/v1/query"

st.title("Enterprise AI Assistant")
st.caption("Powered by Llama 3.2, FastAPI, and Intelligent Routing")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box for the user
if user_input := st.chat_input("Ask a question..."):
    # 1. Show user message in UI
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Call your FastAPI Backend
    with st.chat_message("assistant"):
        with st.spinner("Routing and processing..."):
            try:
                # Send the HTTP POST request to app.py
                response = requests.post(API_URL, json={"question": user_input})
                response.raise_for_status()
                
                # Parse the JSON response from your API
                data = response.json()
                answer = data["pipeline_result"]["answer"]
                route = data["routed_to"]
                
                # Display the answer and the debug info
                st.markdown(answer)
                st.caption(f"*(Routed via: {route})*")
                
                # Save assistant response to history
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"Failed to connect to backend API. Is Uvicorn running? Error: {e}")