from __future__ import annotations

import logging
from pathlib import Path

from pathology_agent.io_utils import ensure_dir


def setup_logger(output_dir: str | None = None, name: str = "pathology_agent") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if output_dir:
        ensure_dir(output_dir)
        file_handler = logging.FileHandler(Path(output_dir) / "run.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
