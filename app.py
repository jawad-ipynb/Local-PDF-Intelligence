
import streamlit as st

from pdf_utils import extract_pdf
from chunking import chunk_pages
from retriever import HybridRetriever
from qa import generate_answer

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FINAL_TOP_K,
    RERANKER_ENABLED
)


st.set_page_config(
    page_title="VeriRAG",
    page_icon="📚",
    layout="wide"
)


st.title("VeriRAG")
st.caption(
    "Local document intelligence powered by Ollama"
)


# ==============================
# SESSION STATE
# ==============================

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process documents",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.subheader("Settings")

    show_sources = st.checkbox(
        "Show retrieved sources",
        value=True
    )

    st.caption(
        f"Chunk size: {CHUNK_SIZE} words"
    )

    st.caption(
        f"Chunk overlap: {CHUNK_OVERLAP} words"
    )

    st.caption(
        f"Final retrieval: {FINAL_TOP_K} passages"
    )

    st.caption(
        f"Reranking enabled: {RERANKER_ENABLED}"
    )

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==============================
# PROCESS DOCUMENTS
# ==============================

if process_button:

    if not uploaded_files:

        st.warning(
            "Please upload at least one PDF."
        )

    else:

        all_chunks = []
        document_names = []

        progress = st.progress(0)

        for file_index, uploaded_file in enumerate(
            uploaded_files
        ):

            try:

                file_bytes = uploaded_file.getvalue()

                pages = extract_pdf(
                    file_bytes
                )

                chunks = chunk_pages(
                    pages
                )

                for chunk in chunks:

                    chunk["document"] = (
                        uploaded_file.name
                    )

                    chunk["chunk_id"] = (
                        len(all_chunks)
                    )

                    all_chunks.append(
                        chunk
                    )

                document_names.append(
                    uploaded_file.name
                )

                st.success(
                    f"Processed: {uploaded_file.name}"
                )

            except Exception as exc:

                st.error(
                    f"Could not process "
                    f"{uploaded_file.name}: {exc}"
                )

            progress.progress(
                (file_index + 1)
                / len(uploaded_files)
            )

        if all_chunks:

            with st.spinner(
                "Building semantic index..."
            ):

                retriever = HybridRetriever(
                    all_chunks
                )

            st.session_state.chunks = (
                all_chunks
            )

            st.session_state.retriever = (
                retriever
            )

            st.session_state.document_names = (
                document_names
            )

            st.session_state.messages = []

            st.success(
                f"Indexed {len(all_chunks)} chunks "
                f"from {len(document_names)} documents."
            )


# ==============================
# DOCUMENT STATUS
# ==============================

if st.session_state.document_names:

    st.info(
        "Loaded documents: "
        + ", ".join(
            st.session_state.document_names
        )
    )


# ==============================
# DISPLAY CHAT HISTORY
# ==============================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ==============================
# CHAT INPUT
# ==============================

query = st.chat_input(
    "Ask a question about your documents..."
)


if query:

    if st.session_state.retriever is None:

        st.warning(
            "Upload and process documents first."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):

            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents..."
            ):

                passages = (
                    st.session_state.retriever
                    .retrieve(
                        query,
                        top_k=FINAL_TOP_K
                    )
                )

                if RERANKER_ENABLED:

                    try:

                        from reranker import (
                            PassageReranker
                        )

                        reranker = (
                            PassageReranker()
                        )

                        passages = (
                            reranker.rerank(
                                query,
                                passages,
                                top_k=FINAL_TOP_K
                            )
                        )

                    except Exception as exc:

                        st.warning(
                            "Reranking failed. "
                            "Using hybrid retrieval results."
                        )

                result = generate_answer(
                    query,
                    passages
                )

                answer = result["answer"]

                st.markdown(answer)

                if show_sources and passages:

                    with st.expander(
                        "View retrieved sources"
                    ):

                        for index, passage in enumerate(
                            passages,
                            start=1
                        ):

                            document = passage.get(
                                "document",
                                "Unknown document"
                            )

                            page = passage.get(
                                "page",
                                "Unknown"
                            )

                            st.markdown(
                                f"**Source {index}: "
                                f"{document}, page {page}**"
                            )

                            st.write(
                                passage["text"]
                            )

                            st.divider()

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
