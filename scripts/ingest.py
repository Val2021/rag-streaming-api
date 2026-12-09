import argparse
import asyncio
import json
import logging
from pathlib import Path
import httpx
from uuid import uuid5, NAMESPACE_URL
from prefect import flow, task, get_run_logger
from prefect.cache_policies import NO_CACHE

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.core.settings import settings
from app.rag.embedder import Embedder
from app.rag.ingestion import DocumentIngestionService
from scripts.create_collection import ensure_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


BATCH_SIZE = 32
#CHECKPOINT_FILE = Path(".ingest_checkpoint.json")
CHECKPOINT_FILE = Path(
    f".ingest_checkpoint_{settings.collection_name}.json"
)

def save_checkpoint(next_start: int) -> None:
    CHECKPOINT_FILE.write_text(
        json.dumps({"next_start": next_start}),
        encoding="utf-8",
    )


def load_checkpoint() -> int:
    if not CHECKPOINT_FILE.exists():
        return 0

    data = json.loads(
        CHECKPOINT_FILE.read_text(encoding="utf-8")
    )

    return int(data.get("next_start", 0))


def clear_checkpoint() -> None:
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

@task(name="validate-embedding-api", cache_policy=NO_CACHE)
async def validate_embedding_api() -> None:
    logger = get_run_logger()

    embedder = Embedder()

    embedding = await embedder.embed_text(
        "AI Gateway connectivity test."
    )

    if len(embedding) != settings.embedding_dimension:
        raise ValueError(
            f"Invalid embedding dimension: {len(embedding)}"
        )

    logger.info(
        "AI Gateway validated successfully. Dimensions: %s",
        len(embedding),
    )

@task(name="ensure-collection", cache_policy=NO_CACHE)
def prepare_collection() -> None:
    ensure_collection()

@task(name="process-documents", cache_policy=NO_CACHE)
def process_documents(data_dir: Path):
    ingestion_service = DocumentIngestionService()

    return ingestion_service.process_directory(data_dir)

@task(name="generate-embeddings", cache_policy=NO_CACHE)
async def generate_embeddings(
    embedder: Embedder,
    texts: list[str],
) -> list[list[float]]:

    embeddings = await embedder.embed_texts(texts)

    if len(embeddings) != len(texts):
        raise ValueError(
            f"Expected {len(texts)} embeddings, "
            f"received {len(embeddings)}."
        )

    for index, vector in enumerate(embeddings):
        if len(vector) != settings.embedding_dimension:
            raise ValueError(
                f"Invalid dimension at index {index}: "
                f"{len(vector)}"
            )

    return embeddings

@task(name="upsert-qdrant", cache_policy=NO_CACHE)
def upsert_qdrant(
    client: QdrantClient,
    points: list[PointStruct],
) -> None:

    client.upsert(
        collection_name=settings.collection_name,
        points=points,
        wait=True,
    )


@flow(name="rag-ingestion", log_prints=True)
async def ingest(dry_run: bool = False, start: int = 0,) -> None:
    logger = get_run_logger()
    data_dir = Path("data")

    if start < 0:
        raise ValueError("Start must be greater than or equal to 0.")

    if not dry_run and start == 0:
        checkpoint_start = load_checkpoint()

        if checkpoint_start > 0:
            start = checkpoint_start

            logger.info(
                "Resuming ingestion from checkpoint: %s",
                start,
            )

    if not dry_run:
        await validate_embedding_api()
        prepare_collection()

    chunks = process_documents(data_dir)

    logger.info("Total chunks generated: %s", len(chunks))

    if not chunks:
        logger.warning("No PDF files or chunks found.")
        return

    if start >= len(chunks):
        logger.info(
            "Nothing to ingest. Start=%s, total chunks=%s.",
            start,
            len(chunks),
        )
        if not dry_run:
            clear_checkpoint()
        return

    if dry_run:
        print("\nDry run enabled. No embeddings or Qdrant uploads will be performed.")

        for chunk in chunks[start : start + 5]:
            print("\n---")
            print(f"Source: {chunk['metadata'].get('source')}")
            print(f"Chunk ID: {chunk['metadata'].get('chunk_id')}")
            print(chunk["text"][:500])

        return

    embedder = Embedder()

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )

    chunks_to_ingest = chunks[start:]

    logger.info(
        "Chunks to ingest: %s (starting from index %s)",
        len(chunks_to_ingest),
        start,
    )

    for batch_start in range(
        0,
        len(chunks_to_ingest),
        BATCH_SIZE,
    ):
        batch = chunks_to_ingest[
            batch_start : batch_start + BATCH_SIZE
        ]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        current_start = start + batch_start

        try:
            embeddings = await generate_embeddings(embedder, texts)

        except httpx.HTTPStatusError as exc:
            save_checkpoint(current_start)

            status_code = exc.response.status_code

            if status_code == 429:
                logger.warning(
                    "Rate limit reached. Checkpoint: %s",
                    current_start,
                )
            else:
                logger.error(
                    "AI Gateway HTTP error. Status=%s | Checkpoint=%s",
                    status_code,
                    current_start,
                )

            logger.info(
                "Ingestion stopped. Resume from chunk %s.",
                current_start,
            )

            raise

        except Exception:
            save_checkpoint(current_start)

            logger.exception(
                "Unexpected error while processing batch starting at chunk %s.",
                current_start,
            )

            raise

        points = []

        for chunk, embedding in zip(
            batch,
            embeddings,
            strict=True,
        ):
            points.append(
                PointStruct(
                    id=str(
                        uuid5(
                            NAMESPACE_URL,
                            f"{chunk['metadata']['source']}:{chunk['metadata']['chunk_id']}",
                        )
                    ),
                    vector=embedding,
                    payload={
                        "text": chunk["text"],
                        **chunk["metadata"],
                    },
                )
            )

        try:
            upsert_qdrant(client, points)

        except Exception:
            save_checkpoint(current_start)

            logger.exception(
                "Failed to upload batch starting at chunk %s to Qdrant.",
                current_start,
            )

            raise

        next_start = current_start + len(batch)

        save_checkpoint(next_start)

        logger.info(
            "Uploaded %s/%s chunks",
            min(next_start, len(chunks)),
            len(chunks),
        )

    clear_checkpoint()

    logger.info("Ingestion completed successfully.")


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Process PDFs without generating embeddings "
            "or uploading to Qdrant."
        ),
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start ingestion from this chunk index.",
    )

    args = parser.parse_args()

    if args.start < 0:
        parser.error("--start must be greater than or equal to 0")

    asyncio.run(
        ingest(
            dry_run=args.dry_run,
            start=args.start,
        )
    )

if __name__ == "__main__":
    main()
