import streamlit as st
import os
import uuid
from dotenv import load_dotenv

# Import the generation function from the user's retrieval.py
from retrieval import generate_response

# Load environment variables
load_dotenv()

st.set_page_config(page_title="PDF RAG Agent", layout="wide")

# Persistent State Initialization
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    
# Check API Key
api_key = os.environ.get("GROQ_API_KEY")

st.title("Retrieval-Augmented AI Assistant for Document Question Answering")

# Sidebar


# --- Main Chat Area ---

# We'll use Streamlit's session state to temporarily hold the UI messages
# since retrieving them all from `store` dict in retrieval.py requires 
# importing `store` and parsing. Streamlit state is easier for UI rendering.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input
if prompt := st.chat_input("Ask a question about the PDF..."):
    if not os.environ.get("GROQ_API_KEY"):
        st.error("Please provide a Groq API Key.")
        st.stop()
        
    # 1. Display user prompt in UI
    st.chat_message("user").markdown(prompt)
    
    # 2. Add to UI state
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 3. Generate response using retrieval.py
    with st.spinner("Thinking..."):
        try:
            response = generate_response(prompt, session_id=st.session_state.session_id)
            
            # 4. Display assistant response in UI
            with st.chat_message("assistant"):
                st.markdown(response)
                
            # 5. Add to UI state
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        except Exception as e:
            st.error(f"Error generating response: {e}")
