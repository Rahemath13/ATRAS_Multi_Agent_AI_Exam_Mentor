"""Safe structured logging configuration that redacts sensitive values."""

import logging
import re
import sys

_SECRET_PATTERN = re.compile(
    r"(gsk_[A-Za-z0-9_-]+|GROQ_API_KEY\s*=\s*\S+|api[_-]?key\s*[:=]\s*['\"]?\S+)",
    re.IGNORECASE,
)


class SecretRedactionFilter(logging.Filter):
    """Mask potential API keys or tokens from log output."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if _SECRET_PATTERN.search(msg):
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", msg)
            record.args = ()
        return True


def configure_logging(level: str = "INFO", use_stderr: bool = True) -> None:
    """Configure application logging.

    Uses stderr by default so STDIO MCP servers never corrupt stdout JSON-RPC frames.
    """
    stream = sys.stderr if use_stderr else sys.stdout
    handler = logging.StreamHandler(stream)
    handler.addFilter(SecretRedactionFilter())
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(handler)

    # Silence noisy third-party loggers slightly
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

