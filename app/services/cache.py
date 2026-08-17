import logging
import uuid
import numpy as np
import redis.asyncio as redis
from redis.exceptions import ResponseError
from app.core.config import Settings, get_settings
from app.core.exceptions import CacheServiceError

logger = logging.getLogger(__name__)


class CacheResult:
    def __init__(self, is_hit: bool, response_text: str | None = None, similarity: float = 0.0):
        self.is_hit = is_hit
        self.response_text = response_text
        self.similarity = similarity


class RedisVectorCache:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        # Binary responses are preserved so prompt_vector raw bytes remain uncorrupted
        self.redis_client = redis.Redis.from_url(
            self.settings.REDIS_URL,
            decode_responses=False
        )

    async def init_index(self) -> None:
        try:
            try:
                await self.redis_client.execute_command("FT.INFO", self.settings.INDEX_NAME)
                logger.info("Vector index '%s' already exists.", self.settings.INDEX_NAME)
                return
            except ResponseError as err:
                if "Unknown Index name" not in str(err) and "no such index" not in str(err).lower():
                    raise err

            # HNSW is selected over FLAT index because it provides O(log N) search latency,
            # which is essential for sub-10ms microservice responses at scale.
            # COSINE distance is used because FastEmbed outputs normalized embeddings;
            # in Redis VSS, cosine distance d = 1 - cosine_similarity.
            await self.redis_client.execute_command(
                "FT.CREATE",
                self.settings.INDEX_NAME,
                "ON", "HASH",
                "PREFIX", "1", self.settings.KEY_PREFIX,
                "SCHEMA",
                "prompt_text", "TEXT",
                "response_text", "TEXT",
                "prompt_vector", "VECTOR", "HNSW", "6",
                "TYPE", "FLOAT32",
                "DIM", str(self.settings.EMBEDDING_DIMENSION),
                "DISTANCE_METRIC", "COSINE"
            )
            logger.info("Successfully created Redis vector search index '%s'.", self.settings.INDEX_NAME)
        except Exception as err:
            logger.error("Error initializing Redis vector index: %s", err)
            raise CacheServiceError(f"Index initialization failed: {err}") from err

    async def search(self, vector: np.ndarray) -> CacheResult:
        try:
            vector_bytes = vector.astype(np.float32).tobytes()
            # RediSearch DIALECT 2 is explicitly required for VSS KNN query parameter binding
            query_str = "*=>[KNN 1 @prompt_vector $vec_blob AS distance]"
            
            raw_response = await self.redis_client.execute_command(
                "FT.SEARCH",
                self.settings.INDEX_NAME,
                query_str,
                "PARAMS", "2", "vec_blob", vector_bytes,
                "SORTBY", "distance", "ASC",
                "RETURN", "3", "prompt_text", "response_text", "distance",
                "DIALECT", "2"
            )

            if not raw_response or raw_response[0] == 0 or len(raw_response) < 3:
                return CacheResult(is_hit=False)

            fields = raw_response[2]
            field_map = {}
            for i in range(0, len(fields), 2):
                key = fields[i].decode("utf-8") if isinstance(fields[i], bytes) else fields[i]
                val = fields[i + 1]
                if isinstance(val, bytes):
                    try:
                        val = val.decode("utf-8")
                    except UnicodeDecodeError:
                        pass
                field_map[key] = val

            distance = float(field_map.get("distance", 1.0))
            similarity = 1.0 - distance

            if similarity >= self.settings.SIMILARITY_THRESHOLD:
                logger.info("Cache HIT with similarity %.4f", similarity)
                return CacheResult(
                    is_hit=True,
                    response_text=field_map.get("response_text"),
                    similarity=similarity
                )

            logger.info("Cache MISS (highest similarity %.4f below threshold %.2f)",
                        similarity, self.settings.SIMILARITY_THRESHOLD)
            return CacheResult(is_hit=False, similarity=similarity)

        except Exception as err:
            logger.error("Vector search error: %s", err)
            raise CacheServiceError(f"Vector search failed: {err}") from err

    async def store(self, prompt: str, response: str, vector: np.ndarray) -> None:
        try:
            key = f"{self.settings.KEY_PREFIX}{uuid.uuid4().hex}"
            vector_bytes = vector.astype(np.float32).tobytes()
            
            mapping = {
                "prompt_text": prompt.encode("utf-8"),
                "response_text": response.encode("utf-8"),
                "prompt_vector": vector_bytes
            }
            await self.redis_client.hset(key, mapping=mapping)
            logger.info("Persisted new entry to vector cache key %s", key)
        except Exception as err:
            logger.error("Failed to store cache record: %s", err)
            raise CacheServiceError(f"Cache write failed: {err}") from err

    async def close(self) -> None:
        await self.redis_client.aclose()
