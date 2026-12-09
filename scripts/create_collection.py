from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.core.settings import settings


def ensure_collection() -> None:
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )

    try:
        if client.collection_exists(
            collection_name=settings.collection_name
        ):
            print(
                f"Collection '{settings.collection_name}' "
                "already exists. Preserving existing data."
            )
            return

        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VectorParams(
                size=settings.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )

        print(

            f"Collection '{settings.collection_name}' created successfully."
        )
    finally:
            client.close()

if __name__ == "__main__":
    ensure_collection()
