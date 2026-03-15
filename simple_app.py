import streamlit as st
import PyPDF2
import openai
import os
from typing import List
import tempfile
import io

# Simple document processor class
class SimpleDocProcessor:
    def __init__(self, chunk_size=1000):
        self.chunk_size = chunk_size
    
    def extract_text_from_pdf(self, uploaded_file) -> str:
        """Extract text from uploaded PDF file"""
        text = ""
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    def chunk_text(self, text: str) -> List[str]:
        """Simple text chunking"""
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
        return chunks

# Simple RAG system
class SimpleRAG:
    def __init__(self, api_key: str):
        self.api_key = api_key
        openai.api_key = api_key
        self.chunks = []
    
    def add_document(self, text: str):
        """Add document chunks to the system"""
        processor = SimpleDocProcessor()
        self.chunks = processor.chunk_text(text)
    
    def find_relevant_chunks(self, query: str, top_k: int = 3) -> List[str]:
        """Simple keyword-based relevance (basic implementation)"""
        query_words = set(query.lower().split())
        scored_chunks = []
        
        for chunk in self.chunks:
            chunk_words = set(chunk.lower().split())
            score = len(query_words.intersection(chunk_words))
            scored_chunks.append((score, chunk))
        
        # Sort by score and return top_k
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored_chunks[:top_k]]
    
    def answer_query(self, query: str) -> str:
        """Generate answer using OpenAI GPT"""
        relevant_chunks = self.find_relevant_chunks(query)
        context = "\n\n".join(relevant_chunks)
        
        prompt = f"""Based on the following document excerpts, answer the user's question. If the information is not available in the excerpts, say so.

Document excerpts:
{context}

Question: {query}

Answer:"""
        
        try:
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided document context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"

def main():
    st.set_page_config(
        page_title="Simple AI Document Assistant",
        page_icon="📄",
        layout="wide"
    )
    
    st.title("🤖 Simple AI Document Assistant")
    st.markdown("Upload a PDF and ask questions about it!")
    
    # Initialize session state
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Setup")
        
        # API Key input
        api_key = st.text_input(
            "OpenAI API Key", 
            type="password",
            help="Get your API key from https://platform.openai.com/api-keys"
        )
        
        if not api_key:
            st.warning("⚠️ Please enter your OpenAI API key")
            return
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload PDF", 
            type="pdf",
            help="Upload a PDF document to analyze"
        )
        
        if uploaded_file:
            st.success(f"✅ File: {uploaded_file.name}")
            
            if st.button("📝 Process Document", type="primary"):
                with st.spinner("Processing your document..."):
                    try:
                        # Extract text
                        processor = SimpleDocProcessor()
                        text = processor.extract_text_from_pdf(uploaded_file)
                        
                        if not text.strip():
                            st.error("❌ No text found in PDF")
                            return
                        
                        # Create RAG system
                        rag = SimpleRAG(api_key)
                        rag.add_document(text)
                        
                        # Store in session
                        st.session_state.rag_system = rag
                        
                        st.success("✅ Document processed!")
                        st.info(f"📊 Found {len(rag.chunks)} text chunks")
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
    
    # Main chat area
    if st.session_state.rag_system:
        st.header("💬 Ask Questions")
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask about your document..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = st.session_state.rag_system.answer_query(prompt)
                    st.write(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Clear chat button
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    else:
        # Instructions
        st.info("👆 Upload a PDF document and process it to start asking questions!")
        
        st.markdown("""
        ### 💡 Example Questions:
        - **Bank Statements**: "What were my total expenses?", "Summarize my spending"
        - **Reports**: "What are the key findings?", "Summarize the conclusions"
        - **Papers**: "What is the main topic?", "What are the results?"
        """)

if __name__ == "__main__":
    main()