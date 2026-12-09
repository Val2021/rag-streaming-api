import httpx

from app.core.settings import settings


class Embedder:
    def __init__(self) -> None:
        self.url = settings.embedding_url


    async def embed_text(self, text: str) -> list[float]:
        embeddings = await self.embed_texts([text])
        return embeddings[0]

    async def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                self.url,
                json={
                    "input": texts,
                    "encoding_format": "float",
                },
            )

            response.raise_for_status()
            data = response.json()

        return [
            item["embedding"]
            for item in data["data"]
        ]
