class SemanticCacheException(Exception):
    pass


class EmbeddingGenerationError(SemanticCacheException):
    def __init__(self, message: str = "Failed to generate text embedding"):
        self.message = message
        super().__init__(self.message)


class CacheServiceError(SemanticCacheException):
    def __init__(self, message: str = "Redis cache service operation failed"):
        self.message = message
        super().__init__(self.message)
