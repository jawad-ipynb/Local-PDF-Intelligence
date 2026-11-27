
import hashlib
import streamlit as st

from chunking import chunk_pages
from pdf_utils import extract_pdf
from qa import answer_question, extract_document_profile
from retriever import Retriever


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Nexus AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "messages": [],
    "index_key": None,
    "pages": [],
    "chunks": [],
    "retriever": None,
    "profile": None,
    "document_name": None,
    "document_ready": False,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */

.stApp {
    background: #171717;
    color: #eeeeee;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #101010;
    border-right: 1px solid #292929;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

section[data-testid="stSidebar"] * {
    color: #e5e5e5;
}

.sidebar-brand {
    font-size: 23px;
    font-weight: 700;
    padding: 8px 5px 25px 5px;
    letter-spacing: -0.7px;
}

.sidebar-caption {
    color: #929292 !important;
    font-size: 12px;
    font-weight: 600;
    margin-top: 25px;
    margin-bottom: 10px;
    text-transform: uppercase;
}

/* Buttons */

.stButton > button {
    background: #252525;
    color: #eeeeee;
    border: 1px solid #383838;
    border-radius: 10px;
    min-height: 42px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #343434;
    border-color: #555555;
    color: white;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: #222222;
    border: 1px dashed #555555;
    border-radius: 16px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: #202020;
    border: 1px solid #303030;
    border-radius: 16px;
    padding: 16px;
    margin-bottom: 15px;
}

/* Chat input */

[data-testid="stChatInput"] {
    background: #252525;
    border: 1px solid #444444;
    border-radius: 18px;
}

[data-testid="stChatInput"] textarea {
    color: white;
}

/* Welcome screen */

.welcome-icon {
    font-size: 42px;
    color: #eeeeee;
    text-align: center;
    margin-bottom: 15px;
}

.welcome-title {
    font-size: 36px;
    font-weight: 650;
    text-align: center;
    letter-spacing: -1.3px;
    color: #f5f5f5;
    margin-bottom: 12px;
}

.welcome-subtitle {
    font-size: 16px;
    color: #999999;
    text-align: center;
    margin-bottom: 35px;
}

/* Document badge */

.document-badge {
    background: #252525;
    border: 1px solid #3b3b3b;
    padding: 12px 16px;
    border-radius: 12px;
    color: #d8d8d8;
    margin-bottom: 20px;
}

/* Miscellaneous */

div[data-testid="stMetric"] {
    background: #222222;
    padding: 12px;
    border-radius: 12px;
}

hr {
    border-color: #303030;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">✦ Nexus AI</div>',
        unsafe_allow_html=True
    )

    if st.button("＋  New Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.markdown(
        '<div class="sidebar-caption">Workspace</div>',
        unsafe_allow_html=True
    )

    if st.session_state.document_ready:
        st.success("Document ready")
        st.caption(st.session_state.document_name)
    else:
        st.caption("No document uploaded")

    st.markdown(
        '<div class="sidebar-caption">Settings</div>',
        unsafe_allow_html=True
    )

    with st.expander("AI configuration"):

        chunk_size = st.slider(
            "Chunk size",
            100,
            500,
            250,
            50
        )

        overlap = st.slider(
            "Chunk overlap",
            0,
            100,
            40,
            10
        )

        top_k = st.slider(
            "Retrieved passages",
            2,
            10,
            5
        )

        model = st.text_input(
            "Ollama model",
            value="llama3.2:3b"
        )

    st.divider()

    st.caption("NEXUS AI")
    st.caption("Private document intelligence")


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="welcome-icon">✦</div>',
    unsafe_allow_html=True
)

uploaded = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"],
    help="Upload a PDF to start asking questions.",
    label_visibility="collapsed"
)


# --------------------------------------------------
# PROCESS PDF
# --------------------------------------------------

if uploaded:

    file_bytes = uploaded.getvalue()

    digest = hashlib.sha256(file_bytes).hexdigest()

    index_key = (
        digest,
        chunk_size,
        overlap
    )

    if st.session_state.index_key != index_key:

        try:

            with st.spinner("Reading and understanding your document..."):

                pages = extract_pdf(file_bytes)

                chunks = chunk_pages(
                    pages,
                    chunk_size=chunk_size,
                    overlap=overlap
                )

                if not chunks:
                    st.error(
                        "No selectable text was found. "
                        "This PDF may contain scanned pages."
                    )
                    st.stop()

                retriever = Retriever(chunks)

                st.session_state.pages = pages
                st.session_state.chunks = chunks
                st.session_state.retriever = retriever
                st.session_state.index_key = index_key
                st.session_state.profile = None
                st.session_state.document_name = uploaded.name
                st.session_state.document_ready = True
                st.session_state.messages = []

            st.rerun()

        except Exception as exc:

            st.error(f"PDF processing failed: {exc}")
            st.stop()


# --------------------------------------------------
# LANDING PAGE
# --------------------------------------------------

if not st.session_state.document_ready:

    st.markdown(
        '<div class="welcome-title">'
        'What would you like to know?'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="welcome-subtitle">'
        'Upload a document and let AI help you understand it.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="document-badge">
            🔒 &nbsp; Your documents are processed locally using Ollama.
            Your PDF content is not sent to a cloud AI service.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Get started")

    st.write("Upload a PDF using the upload area above.")

    st.markdown("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📄 Understand**")
        st.caption("Summarize and explain document content.")

    with col2:
        st.markdown("**🔎 Find information**")
        st.caption("Find names, dates, facts and important details.")

    with col3:
        st.markdown("**💬 Ask questions**")
        st.caption("Have a conversation with your document.")


# --------------------------------------------------
# CHAT PAGE
# --------------------------------------------------

else:

    st.markdown(
        f"""
        <div class="document-badge">
            📄 &nbsp; <strong>{st.session_state.document_name}</strong>
            &nbsp; · &nbsp; {len(st.session_state.pages)} pages
            &nbsp; · &nbsp; {len(st.session_state.chunks)} passages
        </div>
        """,
        unsafe_allow_html=True
    )

    if not st.session_state.messages:

        st.markdown(
            '<div class="welcome-title">'
            'Your document is ready.'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="welcome-subtitle">'
            'Ask anything about the information in your PDF.'
            '</div>',
            unsafe_allow_html=True
        )

    # Display previous messages.

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                if message.get("supported"):
                    st.caption(
                        "✓ Answer generated using document evidence."
                    )

                for source in message.get("sources", []):

                    with st.expander(
                        f"📖 Source: Page {source['page']}"
                    ):

                        st.write(source["text"])

    # Chat input.

    question = st.chat_input(
        "Ask anything about your document..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.spinner("Thinking and searching your document..."):

            try:

                if st.session_state.profile is None:

                    st.session_state.profile = extract_document_profile(
                        st.session_state.pages,
                        model=model
                    )

                hits = st.session_state.retriever.search(
                    question,
                    k=top_k
                )

                response = answer_question(
                    question=question,
                    hits=hits,
                    profile=st.session_state.profile,
                    model=model
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": response["sources"],
                    "supported": response["supported"]
                })

            except Exception as exc:

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Sorry, something went wrong: {exc}",
                    "sources": [],
                    "supported": False
                })

        st.rerun()
