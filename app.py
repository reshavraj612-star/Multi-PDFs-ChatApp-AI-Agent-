import streamlit as st
import os
from dotenv import load_dotenv
import pypdf
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Define Custom CSS for a stunning premium UI
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    /* CSS Reset & Variable Definitions */
    :root {
        --bg-gradient: radial-gradient(circle at top right, rgba(99, 102, 241, 0.12), rgba(15, 23, 42, 1)),
                       radial-gradient(circle at bottom left, rgba(236, 72, 153, 0.08), rgba(15, 23, 42, 1));
        --primary-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        --primary-hover: linear-gradient(135deg, #4f46e5 0%, #9333ea 50%, #db2777 100%);
        --glass-bg: rgba(30, 41, 59, 0.45);
        --glass-border: rgba(255, 255, 255, 0.08);
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
    }

    /* Global Typography & Styles */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: var(--bg-gradient);
        background-color: #0b0f19;
        color: var(--text-primary);
    }

    /* Headers */
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }

    .title-gradient {
        background: var(--primary-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem !important;
        font-weight: 800 !important;
        line-height: 1.2 !important;
        margin-bottom: 0.25rem !important;
        letter-spacing: -0.03em !important;
        text-shadow: 0 0 40px rgba(99, 102, 241, 0.15);
    }

    .subtitle {
        color: var(--text-secondary);
        font-size: 1.15rem;
        font-weight: 400;
        margin-bottom: 2rem;
    }

    /* Sidebar Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.75) !important;
        backdrop-filter: blur(20px) saturate(190%);
        -webkit-backdrop-filter: blur(20px) saturate(190%);
        border-right: 1px solid var(--glass-border) !important;
    }

    .sidebar-section {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1.25rem;
    }

    /* Glowing Buttons */
    div.stButton > button {
        background: var(--primary-gradient) !important;
        color: white !important;
        border: none !important;
        padding: 0.65rem 1.8rem !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.35) !important;
        transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1) !important;
        width: 100%;
        cursor: pointer;
    }

    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(168, 85, 247, 0.5) !important;
        background: var(--primary-hover) !important;
    }

    div.stButton > button:active {
        transform: translateY(0) !important;
    }

    /* File Uploader styling */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 2px dashed rgba(99, 102, 241, 0.25) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        transition: all 0.3s ease !important;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: #a855f7 !important;
        background: rgba(255, 255, 255, 0.04) !important;
    }

    /* Custom Chat Message styling */
    [data-testid="stChatMessage"] {
        background-color: rgba(30, 41, 59, 0.4) !important;
        border-radius: 20px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        padding: 1.25rem !important;
        margin-bottom: 1rem !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.15) !important;
        transition: all 0.3s ease !important;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: rgba(99, 102, 241, 0.25) !important;
        box-shadow: 0 4px 25px rgba(99, 102, 241, 0.08) !important;
    }

    /* User specific messages style */
    [data-testid="stChatMessage"][data-testid="user"] {
        border-left: 4px solid #6366f1 !important;
        background-color: rgba(99, 102, 241, 0.06) !important;
    }

    /* Assistant specific messages style */
    [data-testid="stChatMessage"][data-testid="assistant"] {
        border-left: 4px solid #ec4899 !important;
        background-color: rgba(236, 72, 153, 0.04) !important;
    }

    /* Input text box customization */
    .stTextInput input {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
        padding: 0.75rem 1rem !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        transition: all 0.2s ease !important;
    }

    .stTextInput input:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
    }

    /* Utility styling */
    .status-badge {
        padding: 0.35rem 0.75rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        margin-top: 0.5rem;
    }

    .status-badge.success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.25);
    }

    .status-badge.idle {
        background-color: rgba(148, 163, 184, 0.15);
        color: #94a3b8;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }

    .doc-item {
        font-size: 0.9rem;
        color: var(--text-secondary);
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0;
    }
</style>
"""

def extract_pdf_text(pdf_docs):
    """
    Extracts plain text from multiple uploaded PDF files.
    """
    text = ""
    for pdf in pdf_docs:
        try:
            pdf_reader = pypdf.PdfReader(pdf)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            st.error(f"Error reading {pdf.name}: {e}")
    return text

def chunk_text(text):
    """
    Splits continuous text into manageable overlapping chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return text_splitter.split_text(text)

def create_vector_store(chunks, api_key):
    """
    Creates and returns a FAISS vector database from text chunks using Gemini Embeddings.
    """
    embeddings = GoogleGenAIEmbeddings(
        model="models/text-embedding-004", 
        google_api_key=api_key
    )
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store

def setup_conversational_chain(vector_store, api_key, model_name="gemini-1.5-flash"):
    """
    Configures the Conversational Retrieval Chain using ChatGoogleGenerativeAI.
    """
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.3
    )
    
    # Custom QA Prompt Template to guide Gemini's replies
    qa_prompt_template = """You are a highly capable AI assistant helping users chat with their uploaded PDF documents. 
Use the following pieces of context to answer the user's question. 
If the answer cannot be found in the provided context, state clearly that "I cannot find the answer in the uploaded documents." Do not attempt to fabricate answers.

Context:
{context}

Question: {question}
Helpful Answer:"""

    qa_prompt = PromptTemplate(
        template=qa_prompt_template, 
        input_variables=["context", "question"]
    )
    
    # Memory for keeping track of the chat history
    memory = ConversationBufferMemory(
        memory_key='chat_history',
        return_messages=True,
        output_key='answer'
    )
    
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": qa_prompt}
    )
    return conversation_chain

def main():
    st.set_page_config(
        page_title="Multi-PDFs ChatApp AI Agent 📚💬",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Inject styling
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    
    # Title
    st.markdown("<h1 class='title-gradient'>Multi-PDFs ChatApp AI Agent 📚💬</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Interact seamlessly with your PDFs using Google Gemini Pro & FAISS Vector DB</p>", unsafe_allow_html=True)
    
    # Initialize Session States
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
        
    # Sidebar
    with st.sidebar:
        st.markdown("### 🔑 Configuration")
        
        # API Key management
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key:
            api_key = st.text_input("Enter Google Gemini API Key:", type="password", help="You can get this key from Google AI Studio")
        else:
            st.markdown("<div style='color: #10b981; font-weight: 500; margin-bottom: 1rem;'>✓ API Key Loaded from Environment</div>", unsafe_allow_html=True)
            
        # Model Selection
        model_name = st.selectbox(
            "Select Gemini Model:",
            ["gemini-1.5-flash", "gemini-1.5-pro"],
            index=0,
            help="gemini-1.5-flash is extremely fast, while gemini-1.5-pro is more suited for complex analytical tasks."
        )
        
        st.markdown("---")
        st.markdown("### 📁 Upload Documents")
        pdf_docs = st.file_uploader(
            "Upload your PDF files here:", 
            type="pdf", 
            accept_multiple_files=True
        )
        
        # Process Button
        if st.button("🚀 Process Documents"):
            if not api_key:
                st.warning("Please provide a Google Gemini API Key to proceed.")
            elif not pdf_docs:
                st.warning("Please upload at least one PDF file first.")
            else:
                with st.spinner("Analyzing and indexing documents..."):
                    # 1. Extract text from PDFs
                    raw_text = extract_pdf_text(pdf_docs)
                    
                    if raw_text.strip() == "":
                        st.error("No extractable text found in the uploaded documents. Please verify they are not scanned images without OCR.")
                    else:
                        # 2. Get text chunks
                        chunks = chunk_text(raw_text)
                        
                        # 3. Create FAISS Vector Store
                        vector_store = create_vector_store(chunks, api_key)
                        
                        # 4. Setup Conversation Chain
                        st.session_state.conversation = setup_conversational_chain(
                            vector_store, api_key, model_name
                        )
                        
                        st.session_state.processed_files = [doc.name for doc in pdf_docs]
                        st.success("Documents processed successfully!")
        
        # Document status indicator
        st.markdown("---")
        st.markdown("### 📊 Status & Info")
        if st.session_state.processed_files:
            st.markdown(
                f'<div class="status-badge success">✓ Active ({len(st.session_state.processed_files)} Files Indexed)</div>',
                unsafe_allow_html=True
            )
            for fname in st.session_state.processed_files:
                st.markdown(f'<div class="doc-item">📄 {fname}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-badge idle">💤 Awaiting Documents</div>', unsafe_allow_html=True)
            
        st.markdown("---")
        st.markdown(
            "<div style='font-size: 0.8rem; color: #94a3b8; text-align: center;'>"
            "Powered by LangChain, Gemini API & FAISS"
            "</div>",
            unsafe_allow_html=True
        )

    # Chat UI Layout
    if not st.session_state.conversation:
        st.info("👈 Please enter your Gemini API Key and upload/process some PDFs in the sidebar to start chatting.")
        
        # Informative features card when empty
        st.markdown("""
        <div style="background: rgba(30, 41, 59, 0.3); border: 1px solid rgba(255, 255, 255, 0.05); padding: 2rem; border-radius: 16px; margin-top: 2rem;">
            <h3 style="margin-top: 0; color: #6366f1;">Features:</h3>
            <ul style="color: #94a3b8; line-height: 1.6;">
                <li><strong>Multiple PDF Uploads:</strong> Process documents simultaneously and search across all of them.</li>
                <li><strong>Dynamic Indexing:</strong> Text splitters chunk pages with overlapping context for optimal search results.</li>
                <li><strong>FAISS Vector Database:</strong> Super-fast local similarity search to feed the most relevant context to the model.</li>
                <li><strong>Gemini Embeddings & Models:</strong> Benefit from Google's high-performance AI engines for precise and insightful replies.</li>
                <li><strong>Chat History Memory:</strong> The conversational agent remembers past interactions for a natural flow.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Display conversation history
        for message in st.session_state.chat_history:
            role = message["role"]
            content = message["content"]
            with st.chat_message(role):
                st.write(content)
                
        # Ask question
        user_query = st.chat_input("Ask a question about your documents:")
        if user_query:
            # Display user message
            with st.chat_message("user"):
                st.write(user_query)
            
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            
            # Generate assistant response
            with st.chat_message("assistant"):
                with st.spinner("Searching and drafting response..."):
                    try:
                        response = st.session_state.conversation({"question": user_query})
                        answer = response.get("answer", "No answer found.")
                        st.write(answer)
                        
                        # Save assistant response
                        st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        st.error(f"Error calling model: {e}")

if __name__ == "__main__":
    main()
