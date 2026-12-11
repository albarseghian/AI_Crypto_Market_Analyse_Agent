"""Daily 10:00 PM (Asia/Yerevan) APScheduler daemon for the AI Crypto Advisory Agent."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv

from run_now import run_pipeline_once

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("crypto_scheduler")


def scheduled_daily_job() -> None:
    logger.info("Triggering scheduled 10:00 PM LangGraph Crypto Advisory run...")
    try:
        run_pipeline_once(open_report=False)
    except Exception as exc:
        logger.exception("Scheduled LangGraph run encountered an error: %s", exc)


def scheduled_weekly_retrain() -> None:
    logger.info("Triggering weekly Sunday ML model refresh (ml.train)...")
    try:
        from ml.train import main as train_main

        train_main()
    except Exception as exc:
        logger.exception("Weekly ML retraining failed: %s", exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily 10:00 PM Crypto Advisory APScheduler Daemon")
    parser.add_argument("--hour", type=int, default=22, help="Hour of day in 24h format (default: 22 for 10:00 PM)")
    parser.add_argument("--minute", type=int, default=0, help="Minute of hour (default: 0)")
    parser.add_argument("--run-on-start", action="store_true", help="Execute one pipeline run immediately upon startup")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    tz_name = os.getenv("TIMEZONE", "Asia/Yerevan")
    scheduler = BlockingScheduler(timezone=tz_name)

    scheduler.add_job(
        scheduled_daily_job,
        trigger=CronTrigger(hour=args.hour, minute=args.minute, timezone=tz_name),
        id="daily_crypto_advisory_2200",
        name="Daily 10:00 PM Crypto Advisory Brief",
        misfire_grace_time=3600,
        coalesce=True,
        replace_existing=True,
    )

    scheduler.add_job(
        scheduled_weekly_retrain,
        trigger=CronTrigger(day_of_week="sun", hour=21, minute=30, timezone=tz_name),
        id="weekly_ml_retrain",
        name="Weekly ML Walk-Forward Retraining",
        misfire_grace_time=3600,
        coalesce=True,
        replace_existing=True,
    )

    def _graceful_shutdown(signum: int, _frame) -> None:
        logger.info("Received signal %d; shutting down APScheduler cleanly...", signum)
        if scheduler.running:
            scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, _graceful_shutdown)
    signal.signal(signal.SIGTERM, _graceful_shutdown)

    if args.run_on_start:
        scheduled_daily_job()

    logger.info(
        "APScheduler daemon active | Daily run scheduled at %02d:%02d (%s). You can still run './run_now.sh' anytime.",
        args.hour,
        args.minute,
        tz_name,
    )
    scheduler.start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
