import streamlit as st
import requests

# ==========================================
# 1. Page Configuration & Styling
# ==========================================
st.set_page_config(
    page_title="AdaptiveK-RAG",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for a better look
st.markdown("""
    <style>
    .stChatMessage { padding: 1rem; border-radius: 0.5rem; }
    .metric-box { 
        background-color: #1E1E1E; 
        padding: 10px; 
        border-radius: 10px; 
        border: 1px solid #333;
        text-align: center;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Sidebar (Settings & RL Info)
# ==========================================
with st.sidebar:
    st.title("⚙️ RAG Settings")
    st.markdown("This system uses **LinUCB (Reinforcement Learning)** to dynamically select the number of documents to retrieve.")
    
    st.divider()
    
    # Option to override the RL agent
    manual_mode = st.toggle("Manual K Override", value=False)
    forced_k = st.selectbox(
        "Select Retrieval Depth (k)", 
        options=[0, 1, 3, 5, 10], 
        index=2,
        disabled=not manual_mode
    )
    
    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Built with FastAPI, LangGraph, and Streamlit.")

# ==========================================
# 3. Main Chat Interface
# ==========================================
st.title("🤖 AdaptiveK-RAG")
st.markdown("Ask a question based on the Wikipedia dataset. The **RL Agent** will decide how many documents it needs to answer your query!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "chosen_k" in message:
            st.caption(f"🧠 **RL Decision:** Retrieved **{message['chosen_k']}** documents.")

# React to user input
if prompt := st.chat_input("Ask a question (e.g., 'Compare Milton Friedman and Robert Solow')"):
    
    # 1. Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    
    # 2. Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 3. Call the FastAPI backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking... (RL Agent is analyzing the query)"):
            try:
                # Prepare the payload
                payload = {"question": prompt}
                if manual_mode:
                    payload["retrieval_k"] = forced_k
                
                # Send request to backend
                response = requests.post("https://adaptivk-e2e.onrender.com/ask", json=payload)
                response.raise_for_status()
                data = response.json()
                
                answer = data["answer"]
                chosen_k = data["chosen_k"]
                
                # Display the answer
                st.markdown(answer)
                st.caption(f"🧠 **RL Decision:** Retrieved **{chosen_k}** documents.")
                
                # Save to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "chosen_k": chosen_k
                })
                
            except requests.exceptions.ConnectionError:
                st.error("❌ **Connection Error:** Cannot reach the backend API. Is `python backend/app.py` running in another terminal?")
            except Exception as e:
                st.error(f"❌ **Error:** {e}")