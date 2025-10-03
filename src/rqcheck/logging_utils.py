
from __future__ import annotations
import logging, time
from contextlib import contextmanager

def get_logger(name: str = "rqcheck") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

@contextmanager
def timed(logger: logging.Logger, msg: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = (time.perf_counter() - t0) * 1000.0
        logger.info(f"{msg} in {dt:.1f} ms")
