# Multi-PDFs ChatApp AI Agent 📚💬

An advanced, feature-rich conversational AI agent built with **LangChain**, **Google Gemini Pro**, and **FAISS Vector DB** that allows you to chat seamlessly with multiple PDF documents. Simply upload your files, let the agent index them, and get instant, context-aware answers to your queries.

---

## 🌟 Key Features

- 📂 **Multi-PDF Uploads**: Process and chat with multiple PDF files simultaneously.
- ⚡ **FAISS Vector Store**: High-performance local similarity search to retrieve relevant document chunks.
- 🤖 **Google Gemini Models**: Leverages `gemini-1.5-flash` or `gemini-1.5-pro` for generating precise, contextual answers.
- 🧠 **Conversational Memory**: Retains the context of your conversation for natural, multi-turn follow-up questions.
- ✨ **Premium Dashboard**: Customized dark glassmorphic UI featuring glowing inputs, smooth hover transitions, and stylized chat bubbles.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Google Gemini API Key** (Get one from [Google AI Studio](https://aistudio.google.com/))

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   cd Multi-PDFs-ChatApp-AI-Agent
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

### Running the App

Start the Streamlit server locally:
```bash
streamlit run app.py
```

Open your browser and navigate to `http://localhost:8501`.

---

## 🛠️ Architecture Workflow

1. **PDF Text Extraction**: Plain text is extracted from uploaded PDF documents.
2. **Text Splitting & Chunking**: The text is broken into 1000-character segments with overlapping boundaries (200 characters) to ensure no context is lost.
3. **Embedding Generation**: Text chunks are converted into dense vector representations using Google GenAI Embeddings (`models/text-embedding-004`).
4. **FAISS Indexing**: A local vector database is built using FAISS.
5. **Conversational QA Chain**: User queries search the FAISS index to extract the most relevant documents, which are passed to the Gemini LLM with chat history.

---

## 📦 Tech Stack

- **UI Framework**: Streamlit
- **AI/LLM Framework**: LangChain
- **Embeddings**: Google GenAI Embeddings
- **Large Language Model**: Google Gemini (1.5-flash / 1.5-pro)
- **Vector DB**: FAISS (Facebook AI Similarity Search)
