
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    print("\nSplitting documents into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    # Remove empty or whitespace-only chunks.
    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    print("Total chunks created:", len(chunks))

    return chunks
