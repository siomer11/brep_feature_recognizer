"""结构化日志管理模块（兼容 loguru 与标准 logging）."""

import logging
import sys

try:
    from loguru import logger as _loguru_logger

    _HAS_LOGURU = True
except ImportError:
    _HAS_LOGURU = False


def get_logger(name: str = "brepfr"):
    """返回统一的日志记录器."""
    if _HAS_LOGURU:
        return _loguru_logger.bind(module=name)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
