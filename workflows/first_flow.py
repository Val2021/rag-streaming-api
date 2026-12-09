
from time import sleep

from prefect import flow, task, get_run_logger


@task
def load_documents():
    logger = get_run_logger()

    documents = ["document_1.pdf", "document_2.pdf"]

    sleep(3)

    logger.info(f"Documents found: {len(documents)}")

    return documents


@task
def process_documents(documents):
    logger = get_run_logger()

    for document in documents:
        logger.info(f"Processing: {document}")
        sleep(3)

    return len(documents)


@flow(name="first-rag-flow")
def first_rag_flow():
    logger = get_run_logger()

    documents = load_documents()
    total = process_documents(documents)

    logger.info(f"Total processed: {total}")

    sleep(10)


if __name__ == "__main__":
    first_rag_flow()
