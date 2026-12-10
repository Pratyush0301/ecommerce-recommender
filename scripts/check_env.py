"""Check the Python environment and configuration before doing any work."""

import importlib
import logging
import shutil
import sys

from recsys.config import PROJECT_ROOT, load_config
from recsys.logging_utils import setup_logging

PACKAGES = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "yaml"]
NEEDED_GB = 3  # raw files (1 GB) and processed files, with headroom
logger = logging.getLogger("check_env")


def main() -> None:
    """Log versions and disk space; exit with an error if something is missing."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    logger.info("Python %s", sys.version.split()[0])
    failed = False
    for name in PACKAGES:
        try:
            logger.info("%s %s", name, importlib.import_module(name).__version__)
        except ImportError as error:
            logger.error("%s cannot be imported: %s", name, error)
            failed = True
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1e9
    logger.info("Free disk space: %.1f GB", free_gb)
    if free_gb < NEEDED_GB:
        logger.error("At least %d GB of free space is needed", NEEDED_GB)
        failed = True
    if failed:
        raise SystemExit("Environment check FAILED")
    logger.info("Environment check PASSED")


if __name__ == "__main__":
    main()

