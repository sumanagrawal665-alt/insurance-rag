import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from data.sample_generator import create_sample_pdfs
from config import DATA_DIR


def ensure_sample_data(data_dir: Path = DATA_DIR):
    """Ensures sample insurance PDFs exist in the specified directory."""
    create_sample_pdfs(data_dir)


def load_pdf_documents(file_paths: List[Path] = None) -> List[Document]:
    """
    Loads PDF documents from a list of file paths or scans the default DATA_DIR.
    Returns a combined list of LangChain Document objects.
    """
    if file_paths is None or len(file_paths) == 0:
        ensure_sample_data(DATA_DIR)
        file_paths = list(DATA_DIR.glob("*.pdf"))

    documents: List[Document] = []
    for path in file_paths:
        path_obj = Path(path)
        if path_obj.exists() and path_obj.suffix.lower() == ".pdf":
            try:
                loader = PyPDFLoader(str(path_obj))
                docs = loader.load()
                # Attach source metadata cleanly
                for doc in docs:
                    doc.metadata["source"] = path_obj.name
                documents.extend(docs)
            except Exception as e:
                print(f"Error loading {path_obj}: {e}")

    return documents
