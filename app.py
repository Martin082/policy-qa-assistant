"""
Simple Streamlit Chat Interface for Policy Q&A Assistant
"""

import streamlit as st
import os
from policy_qa_assistant import (
    load_policy_documents,
    create_vector_store,
    create_qa_chain,
    ask_question,
    CHROMA_PERSIST_DIR
)
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


# Page configuration (must be called before any other Streamlit commands)
# Note: The "missing ScriptRunContext" warning can be safely ignored - it's a Streamlit internal message
st.set_page_config(
    page_title="Policy Q&A Assistant",
    page_icon="📋",
    layout="wide"
)


@st.cache_resource
def initialize_rag_system():
    """
    Initialize the RAG system (cached so it only runs once).
    This loads the vector store and creates the Q&A chain.
    """
    import sys
    from io import StringIO
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        return None, None, "API key not set"
    
    # Suppress print output during initialization (it's handled by Streamlit UI)
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    
    try:
        # Load policy documents
        documents = load_policy_documents()
        
        if not documents:
            sys.stdout = old_stdout
            return None, None, "No policy documents found"
        
        # Create or load vector store
        if os.path.exists(CHROMA_PERSIST_DIR):
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            vectorstore = Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embeddings
            )
        else:
            vectorstore = create_vector_store(documents)
        
        # Create Q&A chain
        qa_chain, retriever = create_qa_chain(vectorstore)
        
        sys.stdout = old_stdout
        return qa_chain, retriever, None
        
    except Exception as e:
        sys.stdout = old_stdout
        return None, None, str(e)


def main():
    """Main Streamlit application"""
    
    # Initialize session state for chat history and RAG system
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
        st.session_state.retriever = None
        st.session_state.initialized = False
    
    # Header
    st.title("📋 Policy Q&A Assistant")
    st.markdown("Ask questions about company policies. Answers are based solely on policy documents.")
    st.divider()
    
    # Initialize RAG system
    if not st.session_state.initialized:
        with st.spinner("🔄 Initializing system..."):
            qa_chain, retriever, error = initialize_rag_system()
            
            if error:
                st.error(f"❌ Error: {error}")
                if error == "API key not set":
                    st.info("💡 Please set your OPENAI_API_KEY environment variable.")
                st.stop()
            
            st.session_state.qa_chain = qa_chain
            st.session_state.retriever = retriever
            st.session_state.initialized = True
        
        st.success("✅ System initialized! You can start asking questions.")
    
    # Chat interface
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if it's an assistant message with sources
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📄 Sources"):
                    for source in message["sources"]:
                        st.write(f"• {source}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about company policies..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Ask the question
                    result = ask_question(
                        st.session_state.qa_chain,
                        st.session_state.retriever,
                        prompt
                    )
                    
                    answer = result['result']
                    sources = result.get('source_documents', [])
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Extract unique source filenames
                    source_files = list(set([
                        doc.metadata.get('source', 'Unknown')
                        for doc in sources
                    ]))
                    
                    # Display sources in expander
                    if source_files:
                        with st.expander("📄 Sources"):
                            for source_file in sorted(source_files):
                                st.write(f"• {source_file}")
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_files
                    })
                    
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
    
    # Sidebar with clear chat button
    with st.sidebar:
        st.header("⚙️ Settings")
        
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        st.markdown("### About")
        st.markdown("""
        This assistant answers questions based on company policy documents.
        
        **Features:**
        - Answers based only on policy documents
        - Shows source citations
        - No memory between questions
        - Strict no-guessing policy
        """)
        
        # Show API key status
        st.divider()
        api_key_set = os.getenv("OPENAI_API_KEY") is not None
        if api_key_set:
            st.success("✅ API Key Configured")
        else:
            st.error("❌ API Key Not Set")


if __name__ == "__main__":
    main()

