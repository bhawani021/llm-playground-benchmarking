import json
import logging

from datetime import datetime, UTC


class JSONFormatter(logging.Formatter):

    def format(self, record: logging.LogRecord) -> str:
        log = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=UTC
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage()
        }

        log.update(getattr(record, "event_data", {}))

        return json.dumps(log)


def configure_logging(
        level: int = logging.INFO
) -> logging.Logger:
    logger = logging.getLogger("llm_playground")

    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()

        handler.setFormatter(JSONFormatter())

        logger.addHandler(handler)

    return logger
