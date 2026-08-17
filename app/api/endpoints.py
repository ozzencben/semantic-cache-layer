import asyncio
import logging
import time
from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from app.core.exceptions import SemanticCacheException
from app.services.cache import CacheResult, RedisVectorCache
from app.services.embedding import EmbeddingService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Semantic Cache"])

_embedding_service = EmbeddingService()
_cache_service = RedisVectorCache()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="LLM prompt text")


class GenerateResponse(BaseModel):
    prompt: str
    response: str
    cached: bool
    similarity: float | None = None
    latency_ms: float


def get_cache_service() -> RedisVectorCache:
    return _cache_service


def get_embedding_service() -> EmbeddingService:
    return _embedding_service


async def _mock_llm_inference(prompt: str) -> str:
    # Emulates typical 180ms round-trip latency of an external LLM API provider
    await asyncio.sleep(0.18)
    return f"Synthesized answer for prompt: '{prompt}'. [Generated via Mock LLM]"


@router.post("/generate", response_model=GenerateResponse)
async def generate_completion(
    payload: GenerateRequest,
    response: Response,
    cache: RedisVectorCache = Depends(get_cache_service),
    embedder: EmbeddingService = Depends(get_embedding_service)
) -> GenerateResponse:
    start_time = time.perf_counter()
    prompt = payload.prompt.strip()

    try:
        vector = embedder.embed_text(prompt)
        hit_result: CacheResult = await cache.search(vector)

        if hit_result.is_hit and hit_result.response_text:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Latency-Ms"] = f"{elapsed_ms:.2f}"

            return GenerateResponse(
                prompt=prompt,
                response=hit_result.response_text,
                cached=True,
                similarity=round(hit_result.similarity, 4),
                latency_ms=round(elapsed_ms, 2)
            )

        llm_response = await _mock_llm_inference(prompt)
        await cache.store(prompt=prompt, response=llm_response, vector=vector)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        response.headers["X-Cache"] = "MISS"
        response.headers["X-Latency-Ms"] = f"{elapsed_ms:.2f}"

        return GenerateResponse(
            prompt=prompt,
            response=llm_response,
            cached=False,
            similarity=round(hit_result.similarity, 4) if hit_result.similarity > 0 else None,
            latency_ms=round(elapsed_ms, 2)
        )

    except SemanticCacheException as err:
        logger.error("Service exception in generation endpoint: %s", err)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(err)
        ) from err
    except Exception as err:
        logger.exception("Unexpected error in generation endpoint")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during prompt execution."
        ) from err
