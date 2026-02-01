class RAGToolboxError(Exception):
    """Base exception for RAGToolbox client errors."""

    def __init__(self, message: str, status_code: int = None):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class ConnectionError(RAGToolboxError):
    """Raised when connection to the server fails."""

    pass


class NotFoundError(RAGToolboxError):
    """Raised when a resource is not found (404)."""

    pass


class ValidationError(RAGToolboxError):
    """Raised when request validation fails (400)."""

    pass


class ServerError(RAGToolboxError):
    """Raised when server returns an error (5xx)."""

    pass


class JobError(RAGToolboxError):
    """Raised when a job fails or times out."""

    pass
