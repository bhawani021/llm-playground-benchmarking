
import json
import logging

from src.logging_config import (
    JSONFormatter,
    configure_logging
)


def create_record():

    return logging.LogRecord(
        name="llm_playground",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="inference_completed",
        args=(),
        exc_info=None
    )


def test_json_formatter():

    formatter = JSONFormatter()

    result = json.loads(
        formatter.format(create_record())
    )

    assert result["level"] == "INFO"
    assert result["logger"] == "llm_playground"
    assert result["message"] == "inference_completed"
    assert "timestamp" in result


def test_structured_event_data():

    record = create_record()

    record.event_data = {
        "request_id": "request-123",
        "model": "llama3.2:3b",
        "status": "success",
        "total_latency": 2.5
    }

    formatter = JSONFormatter()

    result = json.loads(formatter.format(record))

    assert result["request_id"] == "request-123"
    assert result["model"] == "llama3.2:3b"
    assert result["status"] == "success"
    assert result["total_latency"] == 2.5


def test_configure_logging():

    logger = configure_logging()

    assert logger.name == "llm_playground"
    assert logger.level == logging.INFO
    assert logger.propagate is False
    assert isinstance(
        logger.handlers[0].formatter,
        JSONFormatter
    )


def test_duplicate_handlers():

    logger = configure_logging()

    handler_count = len(logger.handlers)

    configure_logging()

    assert len(logger.handlers) == handler_count


def test_custom_log_level():

    logger = configure_logging(logging.DEBUG)

    try:
        assert logger.level == logging.DEBUG
    finally:
        configure_logging(logging.INFO)
