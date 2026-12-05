
from document_loader import load_documents
from text_splitter import split_documents


def main():

    print("=" * 55)
    print("DHARA AI - DOCUMENT PROCESSING")
    print("=" * 55)

    documents = load_documents()

    chunks = split_documents(documents)

    print("\nSample extracted chunk:\n")

    if chunks:
        print(chunks[0].page_content[:1000])

        print("\nSample metadata:")
        print(chunks[0].metadata)

    print("\nDocument preparation completed successfully!")


if __name__ == "__main__":
    main()
