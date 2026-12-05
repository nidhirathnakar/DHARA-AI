
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = ROOT / "data" / "climate_documents" / "raw"


def load_documents():

    print("\nLoading climate documents...")

    pdf_files = list(DOCUMENT_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF documents found in {DOCUMENT_DIR}"
        )

    all_documents = []

    for pdf_file in pdf_files:

        print(f"\nReading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))

        documents = loader.load()

        for document in documents:
            document.metadata["source_file"] = pdf_file.name

        print("Pages extracted:", len(documents))

        all_documents.extend(documents)

    print("\nTotal pages extracted:", len(all_documents))

    return all_documents
