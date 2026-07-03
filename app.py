# pyrefly: ignore [missing-import]
import streamlit as st
import os
import sys
import logging
from pathlib import Path

# Add parent directory to path to import pipeline
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag import RAGPipeline
from config import settings, setup_logging

# Setup logging
setup_logging()
logger = logging.getLogger("streamlit_app")

# Initialize page settings
st.set_page_config(
    page_title="Aether Technologies - Policy Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS injection
st.markdown("""
<style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(135deg, #1D4ED8 0%, #3B82F6 50%, #60A5FA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    .sub-header {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Sidebar styling */
    .sidebar-section {
        background-color: #F8FAFC;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #E2E8F0;
    }
    
    /* Source citations cards */
    .source-badge {
        background-color: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.8rem;
        font-weight: 500;
        display: inline-block;
        margin-right: 6px;
        margin-top: 6px;
    }
    
    .source-container {
        margin-top: 10px;
        border-left: 3px solid #3B82F6;
        padding-left: 10px;
        background-color: #F8FAFC;
        border-radius: 4px;
        padding-top: 6px;
        padding-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Pipeline in Streamlit Session State to cache resources across reruns
@st.cache_resource
def get_cached_pipeline() -> RAGPipeline:
    """Helper to initialize and cache the RAGPipeline instance."""
    logger.info("Initializing cached RAGPipeline inside Streamlit...")
    try:
        return RAGPipeline()
    except Exception as e:
        logger.error(f"Failed to initialize cached RAGPipeline: {e}", exc_info=True)
        # Return None and handle gracefully in UI
        return None


# Helper to re-initialize the pipeline if the user overrides settings (like API keys)
def reset_cached_pipeline():
    st.cache_resource.clear()


# Main app entry point
def main():
    # Sidebar Logo / Header
    st.sidebar.markdown("<h2 style='font-family: Outfit; font-weight: 700; color: #1E293B; margin-top: 0px;'>🛡️ Aether Guard</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("<p style='font-size: 0.85rem; color: #64748B; margin-top: -10px; margin-bottom: 20px;'>Internal Corporate Policy Search Engine</p>", unsafe_allow_html=True)
    
    # ----------------------------------------------------
    # SIDEBAR: API KEY CONFIGURATION & SETTINGS
    # ----------------------------------------------------
    st.sidebar.subheader("Configuration")
    
    # Let user override API key directly in UI
    user_api_key_override = st.sidebar.text_input(
        "Groq API Key Override",
        type="password",
        placeholder="Enter your gsk_... key to override .env",
        help="If your .env file is missing a key, you can enter it here."
    )
    
    if user_api_key_override:
        # Override the setting key dynamically
        settings.groq_api_key = user_api_key_override
        # Trigger re-init if key changes
        if "api_key_used" not in st.session_state or st.session_state.api_key_used != user_api_key_override:
            st.session_state.api_key_used = user_api_key_override
            reset_cached_pipeline()
            
    # Load pipeline
    pipeline = get_cached_pipeline()
    
    # ----------------------------------------------------
    # SIDEBAR: SYSTEM STATUS AND SUMMARY
    # ----------------------------------------------------
    st.sidebar.subheader("System Status")
    
    # 1. DB connection indicator
    if pipeline and pipeline.vector_store:
        st.sidebar.success("Vector Database: CONNECTED")
    else:
        st.sidebar.error("Vector Database: DISCONNECTED")
        
    # 2. LLM availability indicator
    if pipeline and pipeline.llm:
        st.sidebar.success("LLM (Groq LLM): AVAILABLE")
    else:
        st.sidebar.warning("LLM (Groq LLM): UNAVAILABLE")
        st.sidebar.info("Retrieval context will still be displayed, but generation is offline.")
        
    # 3. Model specifications list
    st.sidebar.markdown(f"""
    <div style='font-size: 0.85rem; background-color: #F1F5F9; border-radius: 8px; padding: 10px; margin-top: 10px; border: 1px solid #E2E8F0;'>
        <strong>Specs:</strong><br>
        • Embedder: <code style='font-size: 0.75rem;'>all-MiniLM-L6-v2</code><br>
        • LLM: <code style='font-size: 0.75rem;'>{settings.groq_model_name}</code><br>
        • Vector Store: <code style='font-size: 0.75rem;'>Chroma DB</code>
    </div>
    """, unsafe_allow_html=True)
    
    # ----------------------------------------------------
    # MAIN AREA: TITLE & EXPLAINER
    # ----------------------------------------------------
    st.markdown("<h1 class='main-header'>Aether Technologies</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Search internal policy guidelines regarding Remote Work, Security, and Code of Conduct.</p>", unsafe_allow_html=True)
    
    # Check if DB directory is present at all
    if not settings.chroma_db_dir.exists():
        st.error(
            "⚠️ Vector Database folder 'chroma_db' not found. "
            "Please run `python ingest.py` in your terminal to build the database before querying."
        )
        return

    st.sidebar.subheader("Sample Questions")
    sample_queries = [
        "What is the stipend limit for home office setup?",
        "What are the remote work core availability hours?",
        "What is the rule for password length and rotation?",
        "What is the maximum limit for accepting vendor gifts?",
        "How do I report a security incident?",
        "How many days in advance must I submit a remote work request?",
        "What is the minimum internet download speed required for working from home?",
        "Does the company reimburse monthly internet bills for remote workers?",
        "Which employees are eligible to request remote work arrangements?",
        "How many of my previous passwords am I blocked from reusing?",
        "How is source code classified under the data classification framework?",
        "What keyboard shortcuts must I use to lock my computer screen?",
        "Are gift cards or stock shares from clients allowed?",
        "Within how many days must a potential conflict of interest be reported?",
        "What is the phone number for the anonymous compliance whistleblower hotline?"
    ]

    
    # Render sample questions as buttons
    # Clicking a button loads the question into session state
    for idx, sample in enumerate(sample_queries):
        if st.sidebar.button(sample, key=f"sample_q_{idx}"):
            st.session_state.user_question_input = sample
            
    # Initialize message list in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Render chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            # Display source citations under assistant bubbles if they exist
            if message["role"] == "assistant" and "sources" in message and message["sources"]:
                st.markdown("<div class='source-container'><strong>References:</strong></div>", unsafe_allow_html=True)
                for src in message["sources"]:
                    st.markdown(f"<span class='source-badge'>📄 {src}</span>", unsafe_allow_html=True)

    # ----------------------------------------------------
    # CHAT INPUT & EXECUTION
    # ----------------------------------------------------
    # We support either typing in the input box, or clicking a sample question
    user_query = st.chat_input("Ask a question about company policies...")
    
    # If a sample question was clicked, overwrite user_query
    if "user_question_input" in st.session_state and st.session_state.user_question_input:
        user_query = st.session_state.user_question_input
        # Clear it immediately to avoid infinite loop
        st.session_state.user_question_input = None
        
    if user_query:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)
            
        # Generate and render assistant response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            
            if pipeline:
                with st.spinner("Analyzing corporate documents..."):
                    # Execute RAG query
                    result = pipeline.query(user_query)
                    answer = result["answer"]
                    sources = list(set(doc.metadata.get("source") for doc in result["source_documents"] if doc.metadata.get("source")))
                    
                    # If LLM warning fallback is active, help user configure the key in the UI
                    if "Groq LLM is not configured" in answer:
                        st.info("💡 **Retriever is active!** The database successfully found relevant documents matching your query. To get synthesized answers from the Groq LLM, please enter your Groq API key in the sidebar.")
            else:
                answer = "Error: RAG pipeline failed to initialize."
                sources = []
                
            # Write response
            response_placeholder.markdown(answer)
            
            # Write source badges
            if sources:
                st.markdown("<div class='source-container'><strong>References:</strong></div>", unsafe_allow_html=True)
                for src in sources:
                    st.markdown(f"<span class='source-badge'>📄 {src}</span>", unsafe_allow_html=True)
                    
            # Save assistant message to chat history
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })


if __name__ == "__main__":
    main()
