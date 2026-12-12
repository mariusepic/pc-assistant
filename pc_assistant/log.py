import logging
import sys


def setup(level: str = "INFO") -> None:
    logging.basicConfig(stream=sys.stdout, level=level,
                        format="%(levelname).1s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai", "faster_whisper", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
