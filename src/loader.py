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

    # Load PDF
    loader = PyPDFLoader(
        temp_pdf_path
    )

    docs = loader.load()

    return docs