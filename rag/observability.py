
import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from langsmith import traceable

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Prevent duplicate log files during Streamlit reruns
if not os.getenv("LOGURU_CONFIGURED"):
    logger.add(
        LOG_DIR / "app.log",
        rotation="5 MB",
        retention="7 days",
        level="INFO"
    )
    os.environ["LOGURU_CONFIGURED"] = "true"


def log_info(message):
    logger.info(message)


def log_error(message):
    logger.exception(message)
