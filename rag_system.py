from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from typing import List, Optional
import os

class RAGSystem:
    """RAG (Retrieval Augmented Generation) system for document Q&A."""
    
    def __init__(self, openai_api_key: str, model_name: str = "gpt-3.5-turbo"):
        """
        Initialize the RAG system.
        
        Args:
            openai_api_key: OpenAI API key
            model_name: OpenAI model to use
        """
        self.openai_api_key = openai_api_key
        self.model_name = model_name
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=openai_api_key,
            model="text-embedding-ada-002"
        )
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model_name=model_name,
            temperature=0.1,
            max_tokens=1500
        )
        
        self.vector_store = None
        self.qa_chain = None
    
    def create_vector_store(self, documents: List[Document]):
        """
        Create a vector store from documents.
        
        Args:
            documents: List of Document objects to vectorize
        """
        if not documents:
            raise ValueError("No documents provided to create vector store")
        
        # Create FAISS vector store
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        # Create custom prompt template
        prompt_template = """Use the following pieces of context to answer the human's question. 
If you don't know the answer based on the context provided, just say that you don't know, don't try to make up an answer.
Always provide specific details when available and cite relevant information from the context.

Context: {context}

Question: {question}

Answer: """
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retrieval QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}  # Retrieve top 4 most relevant chunks
            ),
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
    
    def query(self, question: str) -> str:
        """
        Query the RAG system with a question.
        
        Args:
            question: Question to ask about the document
            
        Returns:
            Generated answer based on document context
        """
        if not self.qa_chain:
            raise ValueError("Vector store not created. Please process a document first.")
        
        try:
            # Run the query
            result = self.qa_chain({"query": question})
            
            # Extract the answer
            answer = result.get("result", "I couldn't generate an answer to your question.")
            
            return answer
            
        except Exception as e:
            raise Exception(f"Error during query: {str(e)}")
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Perform similarity search on the vector store.
        
        Args:
            query: Search query
            k: Number of similar documents to return
            
        Returns:
            List of most similar documents
        """
        if not self.vector_store:
            raise ValueError("Vector store not created. Please process a document first.")
        
        return self.vector_store.similarity_search(query, k=k)
    
    def get_retriever_info(self) -> dict:
        """
        Get information about the current retriever setup.
        
        Returns:
            Dictionary with retriever information
        """
        if not self.vector_store:
            return {"status": "No vector store created"}
        
        # Get vector store info
        try:
            # Try to get the number of documents in the vector store
            # This is a simple way to check if the vector store is populated
            test_search = self.vector_store.similarity_search("test", k=1)
            num_docs = len(self.vector_store.docstore._dict) if hasattr(self.vector_store, 'docstore') else "Unknown"
        except:
            num_docs = "Unknown"
        
        return {
            "status": "Vector store created",
            "model": self.model_name,
            "embedding_model": "text-embedding-ada-002",
            "retrieval_chunks": 4,
            "estimated_documents": num_docs
        }