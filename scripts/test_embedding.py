import asyncio

from app.rag.embedder import Embedder


async def main() -> None:
    embedder = Embedder()

    text = "A saúde mental faz parte do cuidado integral na atenção primária."

    embedding = await embedder.embed_text(text)

    print(f"Embedding dimension: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")

    # Test batch embeddings
    texts = [
        "A saúde mental faz parte do cuidado integral.",
        "A atenção primária promove a prevenção de doenças.",
    ]

    embeddings = await embedder.embed_texts(texts)

    print("\nBatch test:")
    print(f"Total embeddings: {len(embeddings)}")

    assert len(embeddings) == len(texts)

    for index, vector in enumerate(embeddings):
        print(f"Embedding {index}: {len(vector)} dimensions")
        assert len(vector) == 1536

    print("Batch test passed!")


if __name__ == "__main__":
    asyncio.run(main())
