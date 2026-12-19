
import streamlit as st
import tempfile
import os
import hashlib

from openai import OpenAI

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# PAGE CONFIGURATION
st.set_page_config(
    page_title="My RAG PDF Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 My RAG PDF Chatbot")
st.write("Upload your PDF and ask questions based on its content.")


# SESSION STATE
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_hash" not in st.session_state:
    st.session_state.processed_hash = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# EMBEDDING MODEL
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# PDF UPLOAD
uploaded_file = st.file_uploader(
    "Upload your PDF file",
    type=["pdf"]
)


# PROCESS PDF
if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()
    current_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if current_hash != st.session_state.processed_hash:

        with st.spinner("Processing your PDF..."):

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                # Load PDF
                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                if not documents:
                    st.error("No pages found in this PDF.")
                    st.stop()

                # Split text
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                chunks = splitter.split_documents(documents)

                if not chunks:
                    st.error("No readable text found in this PDF.")
                    st.stop()

                # Create embeddings
                embeddings = load_embeddings()

                # Create FAISS database
                vectorstore = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                st.session_state.vectorstore = vectorstore
                st.session_state.processed_hash = current_hash
                st.session_state.messages = []

                st.success("PDF processed successfully!")

                st.write("Total pages:", len(documents))
                st.write("Total text chunks:", len(chunks))

            except Exception as e:
                st.error(f"PDF processing error: {e}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# CHATBOT SECTION
if st.session_state.vectorstore is not None:

    st.divider()

    st.subheader("💬 Chat with your PDF")

    st.success("Your PDF is ready. Ask any question!")

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Question input
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding answer..."):

                try:
                    # Retrieve relevant PDF chunks
                    results = st.session_state.vectorstore.similarity_search(
                        question,
                        k=4
                    )

                    context = "\n\n".join(
                        doc.page_content for doc in results
                    )

                    # Ollama Cloud connection
                    client = OpenAI(
                        api_key=st.secrets["OLLAMA_API_KEY"],
                        base_url="https://ollama.com/v1"
                    )

                    # Generate answer
                    response = client.chat.completions.create(
                        model="gemma4:31b",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a helpful PDF assistant. "
                                    "Answer using only the supplied PDF context. "
                                    "If the answer is not present in the context, "
                                    "say that it was not found in the PDF.\n\n"
                                    "PDF CONTEXT:\n" + context
                                )
                            },
                            {
                                "role": "user",
                                "content": question
                            }
                        ],
                        temperature=0.2
                    )

                    answer = response.choices[0].message.content

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Chatbot error: {e}")

else:

    st.info("Please upload a PDF to activate the chatbot.")
    
