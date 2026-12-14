from pathlib import Path
import tempfile

from langchain_community.document_loaders import PyPDFLoader


def load_pdfs(pdf_folder):
    pdf_directory = Path(pdf_folder)
    if not pdf_directory.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdf_directory}")

    pdf_paths = sorted(pdf_directory.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {pdf_directory}")

    documents = []
    for pdf_path in pdf_paths:
        documents.extend(PyPDFLoader(str(pdf_path)).load())

    return documents


# =====================================================
# Load PDF uploaded through Streamlit
# =====================================================
def load_uploaded_pdf(uploaded_file):

    # Create temporary file
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(
            uploaded_file.getvalue()
        )

        temp_pdf_path = tmp_file.name

    # Load PDF, then always remove the temporary copy
    try:
        docs = PyPDFLoader(temp_pdf_path).load()
    finally:
        Path(temp_pdf_path).unlink(missing_ok=True)

    # Show the uploaded name instead of the temp path, and 1-based page
    # numbers (pypdf counts from 0), since the LLM cites both.
    for doc in docs:
        doc.metadata["source"] = uploaded_file.name
        doc.metadata["page"] = doc.metadata["page"] + 1

    return docs
