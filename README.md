# 🤖 AI Document Assistant

A powerful RAG (Retrieval Augmented Generation) application that allows you to upload PDF documents and ask questions about their content using AI.

## 🌟 Features

- **PDF Upload**: Upload any PDF document for analysis
- **Smart Q&A**: Ask natural language questions about your document
- **RAG Technology**: Uses advanced retrieval and generation techniques
- **User-Friendly Interface**: Clean Streamlit web interface
- **Real-time Chat**: Interactive chat interface for seamless conversation

## 🚀 Technologies Used

- **LangChain**: For RAG implementation and document processing
- **OpenAI API**: For embeddings and language model
- **Streamlit**: For the web interface
- **FAISS**: For vector storage and similarity search
- **PyPDF2**: For PDF text extraction

## 📋 Prerequisites

- Python 3.8 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

## 🛠️ Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables** (Optional - you can also enter the API key in the app):
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_actual_api_key_here
   ```

## 🏃‍♂️ Usage

1. **Start the application**:
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Enter your OpenAI API key** in the sidebar

4. **Upload a PDF document** using the file uploader

5. **Process the document** by clicking "Process Document"

6. **Start asking questions** in the chat interface!

## 💡 Example Use Cases

### 📊 Bank Statement Analysis
- Upload: Bank statement PDF
- Ask: "Summarize my spending patterns"
- Ask: "What were my largest expenses last month?"
- Ask: "How much did I spend on groceries?"

### 📄 Contract Review
- Upload: Legal contract PDF
- Ask: "What are the key terms and conditions?"
- Ask: "When does this contract expire?"
- Ask: "What are my obligations under this agreement?"

### 📚 Research Paper Analysis
- Upload: Academic paper PDF
- Ask: "What is the main research question?"
- Ask: "Summarize the methodology"
- Ask: "What are the key findings?"

### 📈 Report Summarization
- Upload: Business report PDF
- Ask: "What are the main conclusions?"
- Ask: "Summarize the financial performance"
- Ask: "What recommendations are made?"

## 🔧 Configuration

### Document Processing Settings
You can modify document processing parameters in `document_processor.py`:
- `chunk_size`: Size of text chunks (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 200)

### RAG System Settings
You can modify RAG parameters in `rag_system.py`:
- `k`: Number of similar chunks to retrieve (default: 4)
- `temperature`: LLM creativity (default: 0.1)
- `max_tokens`: Maximum response length (default: 1500)

## 🏗️ Project Structure

```
Rag_Demo/
├── app.py                 # Main Streamlit application
├── document_processor.py  # PDF processing and chunking
├── rag_system.py         # RAG implementation with LangChain
├── requirements.txt      # Python dependencies
├── .env.example         # Environment variables template
└── README.md           # This file
```

## 🔍 How It Works

1. **Document Upload**: PDFs are uploaded through Streamlit interface
2. **Text Extraction**: PyPDF2 extracts text from PDF pages
3. **Text Chunking**: Documents are split into overlapping chunks
4. **Embedding Creation**: OpenAI creates vector embeddings for each chunk
5. **Vector Storage**: FAISS stores embeddings for fast similarity search
6. **Query Processing**: User questions are embedded and matched against document chunks
7. **Answer Generation**: OpenAI generates contextual answers based on relevant chunks

## ⚠️ Important Notes

- **API Costs**: This application uses OpenAI's API which incurs costs based on usage
- **Document Size**: Large PDFs may take longer to process
- **Internet Connection**: Required for OpenAI API calls
- **Privacy**: Documents are processed locally, but text is sent to OpenAI for embedding and generation

## 🛠️ Troubleshooting

### Common Issues

1. **"No module named 'X'"**
   - Solution: Run `pip install -r requirements.txt`

2. **"Invalid API key"**
   - Solution: Check your OpenAI API key and ensure it's valid

3. **"Empty PDF or no text extracted"**
   - Solution: Ensure your PDF contains extractable text (not just images)

4. **Slow processing**
   - Solution: Try smaller documents or check your internet connection

### Performance Tips

- Use PDFs with clear, extractable text
- Smaller documents (< 50 pages) process faster
- Keep questions specific and focused
- Use descriptive questions for better results

## 📝 License

This project is open source. Feel free to modify and distribute as needed.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this application.

---

**Happy Document Querying!** 🎉