import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List
import io

class DocumentProcessor:
    """Handles PDF processing and text chunking for RAG system."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text as a string
        """
        text = ""
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # Extract text from each page
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    text += page_text + "\n"
                    
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")
        
        return text
    
    def chunk_text(self, text: str, source: str = "document") -> List[Document]:
        """
        Split text into chunks for vector storage.
        
        Args:
            text: Text to be chunked
            source: Source identifier for the document
            
        Returns:
            List of Document objects with chunked text
        """
        # Split text into chunks
        chunks = self.text_splitter.split_text(text)
        
        # Create Document objects
        documents = []
        for i, chunk in enumerate(chunks):
            if chunk.strip():  # Only add non-empty chunks
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": source,
                        "chunk_index": i,
                        "total_chunks": len(chunks)
                    }
                )
                documents.append(doc)
        
        return documents
    
    def process_pdf(self, file_path: str) -> List[Document]:
        """
        Complete processing pipeline: extract text from PDF and chunk it.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects ready for vector storage
        """
        # Extract text
        text = self.extract_text_from_pdf(file_path)
        
        if not text.strip():
            raise Exception("No text could be extracted from the PDF file.")
        
        # Chunk text
        documents = self.chunk_text(text, source=file_path)
        
        if not documents:
            raise Exception("No valid text chunks could be created from the document.")
        
        return documents
    
    def get_document_stats(self, documents: List[Document]) -> dict:
        """
        Get statistics about the processed documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            Dictionary with document statistics
        """
        total_chars = sum(len(doc.page_content) for doc in documents)
        avg_chunk_size = total_chars / len(documents) if documents else 0
        
        return {
            "total_chunks": len(documents),
            "total_characters": total_chars,
            "average_chunk_size": round(avg_chunk_size, 2),
            "chunk_size_setting": self.chunk_size,
            "chunk_overlap_setting": self.chunk_overlap
        }