
from pathlib import Path

from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

from backend.rag.embeddings import get_embeddings


ROOT_DIR = Path(__file__).resolve().parents[2]

VECTOR_DB_PATH = ROOT_DIR / "data" / "vector_db"

COLLECTION_NAME = "dhara_climate_knowledge"


def create_vector_store(documents: list[Document]):

    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings()

    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        path=str(VECTOR_DB_PATH),
        collection_name=COLLECTION_NAME,
        force_recreate=True
    )

    print("\nQdrant vector database created successfully!")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Documents stored: {len(documents)}")

    return vector_store
