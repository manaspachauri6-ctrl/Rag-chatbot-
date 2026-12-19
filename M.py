
import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# -------------------------------
# 1. Page Configuration
# -------------------------------

st.set_page_config(
    page_title="My RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 My RAG PDF Chatbot")

st.write(
    "Upload your PDF and ask questions "
    "based on its content."
)


# -------------------------------
# 2. Load Embedding Model
# -------------------------------

@st.cache_resource
def load_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


# -------------------------------
# 3. PDF Upload
# -------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF file",
    type=["pdf"]
)


# -------------------------------
# 4. Process PDF
# -------------------------------

if uploaded_file is not None:

    if (
        "pdf_name" not in st.session_state
        or st.session_state.pdf_name != uploaded_file.name
        or st.session_state.pdf_bytes != uploaded_file.getvalue()
    ):

        with st.spinner("Processing your PDF..."):

            try:

                # Save uploaded PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    pdf_path = temp_file.name

                # Load PDF
                loader = PyPDFLoader(pdf_path)

                documents = loader.load()

                # Delete temporary file
                os.remove(pdf_path)

                st.success("PDF uploaded successfully!")

                st.write("Total pages:", len(documents))

                # Display PDF text
                if documents:
                    st.subheader("Extracted PDF Text")

                    st.write(
                        documents[0].page_content[:1000]
                    )

                # -------------------------------
                # 5. Text Splitting
                # -------------------------------

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                chunks = text_splitter.split_documents(
                    documents
                )

                st.success("Text splitting completed!")

                st.write("Total chunks:", len(chunks))

                # -------------------------------
                # 6. Embeddings
                # -------------------------------

                embeddings = load_embeddings()

                st.success(
                    "Embedding model loaded successfully!"
                )

                # -------------------------------
                # 7. Create FAISS Database
                # -------------------------------

                vector_db = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                st.success(
                    "FAISS vector database created!"
                )

                # Save data in session
                st.session_state.vector_db = vector_db
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.pdf_bytes = uploaded_file.getvalue()

            except Exception as e:

                st.error(f"Error: {str(e)}")


# -------------------------------
# 8. Ask Questions
# -------------------------------

if "vector_db" in st.session_state:

    st.divider()

    st.subheader("💬 Ask Questions About Your PDF")

    query = st.text_input(
        "Enter your question:",
        placeholder="What is this PDF about?"
    )

    if st.button("Search PDF"):

        if query.strip():

            with st.spinner("Searching relevant information..."):

                results = st.session_state.vector_db.similarity_search(
                    query,
                    k=2
                )

                st.subheader("📚 Search Results")

                if results:

                    for i, doc in enumerate(results):

                        st.write(f"### Result {i + 1}")

                        st.write(doc.page_content)

                        st.write(
                            "Page:",
                            doc.metadata.get("page", "Unknown") + 1
                            if isinstance(
                                doc.metadata.get("page"), int
                            )
                            else "Unknown"
                        )

                        st.divider()

                else:

                    st.warning("No relevant information found.")

        else:

            st.warning("Please enter a question.")
            
