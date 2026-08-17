import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from app.api.endpoints import _cache_service, router as api_router
from app.core.config import get_settings

settings = get_settings()
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Semantic Cache microservice dependencies...")
    await _cache_service.init_index()
    yield
    logger.info("Closing Semantic Cache microservice connections...")
    await _cache_service.close()


app = FastAPI(
    title="Semantic Cache Layer API",
    description="High-performance vector similarity caching for LLM requests.",
    version="0.1.0",
    lifespan=lifespan
)

app.include_router(api_router)


@app.get("/health", tags=["System"])
async def health_check():
    try:
        is_healthy = await _cache_service.redis_client.ping()
        if is_healthy:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"status": "healthy", "redis": "connected"}
            )
    except Exception as err:
        logger.error("Health check failed: %s", err)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "redis": str(err)}
        )
