
from backend.rag.document_loader import load_documents
from backend.rag.text_splitter import split_documents
from backend.rag.vector_store import create_vector_store


def main():

    print("=" * 55)
    print("DHARA AI - CLIMATE KNOWLEDGE INGESTION")
    print("=" * 55)

    print("\n1. Loading climate documents...")

    documents = load_documents()

    print(f"Loaded {len(documents)} document pages.")

    print("\n2. Splitting documents into chunks...")

    chunks = split_documents(documents)

    print(f"Generated {len(chunks)} text chunks.")

    print("\n3. Generating embeddings and storing in Qdrant...")

    vector_store = create_vector_store(chunks)

    print("\n4. Testing document retrieval...")

    results = vector_store.similarity_search(
        "What are the major causes of drought?",
        k=3
    )

    print("\nRetrieved document chunks:")

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Source:", result.metadata.get("source_file", "Unknown"))
        print("Content:", result.page_content[:300])

    print("\n" + "=" * 55)
    print("DHARA AI KNOWLEDGE INGESTION COMPLETED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
