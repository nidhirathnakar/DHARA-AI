
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


ROOT = Path(__file__).resolve().parents[2]

VECTOR_DB_PATH = ROOT / "data" / "vector_db"

COLLECTION_NAME = "dhara_climate_knowledge"


def load_rag_components():

    # Load embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Connect to existing Qdrant collection
    vector_store = QdrantVectorStore.from_existing_collection(
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        path=str(VECTOR_DB_PATH)
    )

    # Load local LLM
    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0.2
    )

    return vector_store, llm


def ask_dhara(question):

    vector_store, llm = load_rag_components()

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    # Retrieve relevant climate documents
    documents = retriever.invoke(question)

    if not documents:
        return {
            "answer": "I could not find relevant information in the available climate documents.",
            "sources": []
        }

    # Prepare context
    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('source_file', 'Unknown')}, "
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"{doc.page_content}"
            for doc in documents
        ]
    )

    # Prepare prompt
    prompt = ChatPromptTemplate.from_template(
        """
You are DHARA AI, an intelligent climate information assistant.

Answer the user's question using only the supplied context.

Rules:
1. Do not invent scientific facts or references.
2. If the context does not contain the answer, clearly say so.
3. Explain technical terms in simple language.
4. Distinguish documented scientific information from interpretation.
5. Refer to source filenames and page numbers where relevant.
6. Do not claim that retrieved documents support something they do not state.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    )

    # Generate answer
    chain = prompt | llm

    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    # Extract unique sources
    sources = []

    for doc in documents:

        source = {
            "file": doc.metadata.get("source_file", "Unknown"),
            "page": doc.metadata.get("page", "Unknown")
        }

        if source not in sources:
            sources.append(source)

    return {
        "answer": response.content,
        "sources": sources
    }


if __name__ == "__main__":

    question = input("\nAsk DHARA AI a climate question: ").strip()

    if not question:
        print("Please enter a valid question.")

    else:

        print("\nSearching climate knowledge base...")

        result = ask_dhara(question)

        print("\n" + "=" * 55)
        print("DHARA AI RESPONSE")
        print("=" * 55)

        print("\n", result["answer"])

        print("\nSOURCES:")

        for source in result["sources"]:
            print(
                f"- {source['file']} | Page {source['page']}"
            )
