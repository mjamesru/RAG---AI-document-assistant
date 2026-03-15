import streamlit as st
import os
from dotenv import load_dotenv
from document_processor import DocumentProcessor
from rag_system import RAGSystem
import tempfile

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="wide"
)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'document_processed' not in st.session_state:
    st.session_state.document_processed = False

def main():
    st.title("🤖 AI Document Assistant")
    st.markdown("Upload a PDF document and ask questions about its content using RAG technology!")
    
    # Sidebar for document upload
    with st.sidebar:
        st.header("📁 Document Upload")
        
        # OpenAI API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Enter your OpenAI API key to use the assistant"
        )
        
        if not api_key:
            st.warning("Please enter your OpenAI API key to proceed.")
            return
        
        # Set the API key
        os.environ["OPENAI_API_KEY"] = api_key
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF document to analyze"
        )
        
        if uploaded_file is not None:
            st.success(f"📄 File uploaded: {uploaded_file.name}")
            
            if st.button("🔧 Process Document", type="primary"):
                with st.spinner("Processing document... This may take a moment."):
                    try:
                        # Save uploaded file temporarily
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                            tmp_file.write(uploaded_file.getvalue())
                            tmp_file_path = tmp_file.name
                        
                        # Initialize document processor
                        doc_processor = DocumentProcessor()
                        
                        # Extract and chunk text
                        documents = doc_processor.process_pdf(tmp_file_path)
                        
                        # Initialize RAG system
                        rag_system = RAGSystem(api_key)
                        
                        # Create vector store
                        rag_system.create_vector_store(documents)
                        
                        # Store in session state
                        st.session_state.rag_system = rag_system
                        st.session_state.document_processed = True
                        
                        # Clean up temporary file
                        os.unlink(tmp_file_path)
                        
                        st.success("✅ Document processed successfully!")
                        st.info("You can now ask questions about your document in the chat below.")
                        
                    except Exception as e:
                        st.error(f"Error processing document: {str(e)}")
    
    # Main chat interface
    if st.session_state.document_processed and st.session_state.rag_system:
        st.header("💬 Chat with your Document")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your document..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.rag_system.query(prompt)
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        error_msg = f"Error generating response: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})
        
        # Clear chat button
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    elif not st.session_state.document_processed:
        # Instructions when no document is processed
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.info("👆 Please upload and process a PDF document to start asking questions!")
            
            # Example questions
            st.markdown("### 💡 Example Questions You Can Ask:")
            st.markdown("""
            - **For Bank Statements**: "Summarize my spending", "What were my largest expenses?"
            - **For Reports**: "What are the key findings?", "Summarize the conclusions"
            - **For Contracts**: "What are the main terms?", "When does this expire?"
            - **For Research Papers**: "What is the main hypothesis?", "What were the results?"
            """)

if __name__ == "__main__":
    main()