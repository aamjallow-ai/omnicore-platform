"""
Scheduler Module - Automated task scheduling and maintenance
"""

import logging
import sqlite3
from datetime import datetime, timedelta
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from pathlib import Path
import json
import asyncio
from typing import Dict, Any
from .etl import FootballETL
from .metrics import FootballMetrics
from .predict import FootballPredictor
from OmniCore.footballai.training.daily_retrainer import DailyRetrainer

logger = logging.getLogger(__name__)


class FootballScheduler:
    """Automated scheduler for football data updates and maintenance"""

    def __init__(self, db_path: str = "D:/FootballAIPro/data/football.db"):
        self.db_path = db_path
        self.scheduler = AsyncIOScheduler()
        self.etl = FootballETL()
        self.metrics = FootballMetrics(db_path)
        self.predictor = FootballPredictor(db_path)
        self.retrainer = DailyRetrainer()
        self.maintenance_mode = False
        self.last_run_times = {}

        # Setup logging
        self.setup_logging()

    def setup_logging(self):
        """Setup logging for scheduler"""
        log_dir = Path("D:/FootballAIPro/logs")
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / f"scheduler_{datetime.now().strftime('%Y%m%d')}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

    async def start(self):
        """Start the scheduler"""
        logger.info("Starting Football Scheduler")

        # Schedule ETL job every 30 minutes
        self.scheduler.add_job(
            self.run_etl_job,
            trigger=IntervalTrigger(minutes=30),
            id='etl_job',
            name='ETL Data Update',
            replace_existing=True
        )

        # Schedule metrics update every hour
        self.scheduler.add_job(
            self.run_metrics_job,
            trigger=IntervalTrigger(hours=1),
            id='metrics_job',
            name='Metrics Update',
            replace_existing=True
        )

        # Schedule predictions update every 2 hours
        self.scheduler.add_job(
            self.run_predictions_job,
            trigger=IntervalTrigger(hours=2),
            id='predictions_job',
            name='Predictions Update',
            replace_existing=True
        )

        self.scheduler.add_job(
            self.run_fixtures_refresh_job,
            trigger=IntervalTrigger(hours=1),
            id='fixtures_refresh_job',
            name='Fixtures Refresh',
            replace_existing=True
        )

        # Schedule cleanup job daily at 2 AM
        self.scheduler.add_job(
            self.run_cleanup_job,
            trigger=IntervalTrigger(hours=24),
            id='cleanup_job',
            name='Daily Cleanup',
            replace_existing=True
        )

        # Schedule health check every 10 minutes
        self.scheduler.add_job(
            self.run_health_check,
            trigger=IntervalTrigger(minutes=10),
            id='health_check',
            name='Health Check',
            replace_existing=True
        )

        # Schedule daily model retraining at 2 AM
        from apscheduler.triggers.cron import CronTrigger
        self.scheduler.add_job(
            self.run_daily_retraining_job,
            trigger=CronTrigger(hour=2, minute=0),
            id='daily_retraining',
            name='Daily Model Retraining',
            replace_existing=True
        )

        self.scheduler.start()
        logger.info("Scheduler started successfully")

        # Run initial jobs
        await self.run_initial_jobs()

    async def stop(self):
        """Stop the scheduler"""
        logger.info("Stopping Football Scheduler")
        self.scheduler.shutdown()
        logger.info("Scheduler stopped")

    async def run_initial_jobs(self):
        """Run initial jobs on startup"""
        logger.info("Running initial jobs")

        try:
            await self.run_etl_job()
            await self.run_metrics_job()
            await self.run_predictions_job()
            logger.info("Initial jobs completed")

        except Exception as e:
            logger.error(f"Error running initial jobs: {e}")

    async def run_etl_job(self):
        """Run ETL job with error handling and retries"""
        if self.maintenance_mode:
            logger.warning("ETL job skipped - maintenance mode active")
            return

        job_id = 'etl_job'
        logger.info("Starting ETL job")

        try:
            self.last_run_times[job_id] = datetime.now()

            # Run ETL with error handling
            success = await self._run_etl_with_retry()

            if success:
                logger.info("ETL job completed successfully")

                # Update system status
                await self.update_system_status('etl', 'success')

            else:
                logger.error("ETL job failed after retries")
                await self.handle_job_failure(job_id, "ETL job failed")

        except Exception as e:
            logger.error(f"ETL job failed: {e}")
            await self.handle_job_failure(job_id, str(e))

    async def run_metrics_job(self):
        """Run metrics computation job"""
        if self.maintenance_mode:
            logger.warning("Metrics job skipped - maintenance mode active")
            return

        job_id = 'metrics_job'
        logger.info("Starting metrics job")

        try:
            self.last_run_times[job_id] = datetime.now()

            # Generate metrics report
            report = self.metrics.generate_metrics_report()

            if 'error' not in report:
                logger.info("Metrics job completed successfully")
                await self.update_system_status('metrics', 'success')
            else:
                logger.error(f"Metrics job failed: {report['error']}")
                await self.handle_job_failure(job_id, report['error'])

        except Exception as e:
            logger.error(f"Metrics job failed: {e}")
            await self.handle_job_failure(job_id, str(e))

    async def run_predictions_job(self):
        """Run predictions generation job"""
        if self.maintenance_mode:
            logger.warning("Predictions job skipped - maintenance mode active")
            return

        job_id = 'predictions_job'
        logger.info("Starting predictions job")

        try:
            self.last_run_times[job_id] = datetime.now()

            # Generate predictions report
            report = self.predictor.generate_predictions_report()

            if 'error' not in report:
                logger.info("Predictions job completed successfully")
                await self.update_system_status('predictions', 'success')
            else:
                logger.error(f"Predictions job failed: {report['error']}")
                await self.handle_job_failure(job_id, report['error'])

        except Exception as e:
            logger.error(f"Predictions job failed: {e}")
            await self.handle_job_failure(job_id, str(e))

    async def run_fixtures_refresh_job(self):
        try:
            from .scrapers import update_get_all_today_fixtures_with_caching
            _ = await asyncio.to_thread(update_get_all_today_fixtures_with_caching)
            await self.update_system_status('fixtures_refresh', 'success')
        except Exception as e:
            await self.handle_job_failure('fixtures_refresh_job', str(e))

    async def run_cleanup_job(self):
        """Run cleanup and maintenance job"""
        logger.info("Starting cleanup job")

        try:
            # Clean old log files (keep last 30 days)
            await self.cleanup_log_files()

            # Clean old temporary files
            await self.cleanup_temp_files()

            # Optimize database
            await self.optimize_database()

            # Update system status
            await self.update_system_status('cleanup', 'success')

            logger.info("Cleanup job completed successfully")

        except Exception as e:
            logger.error(f"Cleanup job failed: {e}")
            await self.handle_job_failure('cleanup', str(e))

    async def run_health_check(self):
        """Run system health check"""
        try:
            health_status = await self.check_system_health()

            if health_status['status'] == 'healthy':
                logger.debug("System health check passed")
            else:
                logger.warning(f"System health check issues: {health_status}")

                # Take corrective action if needed
                if health_status.get('database_issues'):
                    await self.handle_database_issues()

                if health_status.get('data_freshness_issues'):
                    await self.handle_data_freshness_issues()

        except Exception as e:
            logger.error(f"Health check failed: {e}")

    async def _run_etl_with_retry(self, max_retries: int = 3) -> bool:
        """Run ETL with retry logic"""
        for attempt in range(max_retries):
            try:
                logger.info(f"ETL attempt {attempt + 1}/{max_retries}")

                # Run ETL
                self.etl.run_etl()

                return True

            except Exception as e:
                logger.warning(f"ETL attempt {attempt + 1} failed: {e}")

                if attempt < max_retries - 1:
                    # Wait before retry (exponential backoff)
                    wait_time = 2 ** attempt * 60  # 1, 2, 4 minutes
                    logger.info(f"Waiting {wait_time} seconds before retry")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error("All ETL retry attempts failed")

        return False

    async def cleanup_log_files(self):
        """Clean up old log files"""
        log_dir = Path("D:/FootballAIPro/logs")

        if not log_dir.exists():
            return

        cutoff_date = datetime.now() - timedelta(days=30)

        for log_file in log_dir.glob("*.log"):
            try:
                file_time = datetime.fromtimestamp(log_file.stat().st_mtime)

                if file_time < cutoff_date:
                    log_file.unlink()
                    logger.info(f"Deleted old log file: {log_file}")

            except Exception as e:
                logger.error(f"Error cleaning log file {log_file}: {e}")

    async def cleanup_temp_files(self):
        """Clean up temporary files"""
        temp_dirs = [
            Path("D:/FootballAIPro/data/raw/temp"),
            Path("D:/FootballAIPro/data/processed/temp")
        ]

        for temp_dir in temp_dirs:
            if temp_dir.exists():
                try:
                    # Remove files older than 7 days
                    cutoff_date = datetime.now() - timedelta(days=7)

                    for temp_file in temp_dir.glob("*"):
                        if temp_file.is_file():
                            file_time = datetime.fromtimestamp(temp_file.stat().st_mtime)

                            if file_time < cutoff_date:
                                temp_file.unlink()
                                logger.info(f"Deleted temp file: {temp_file}")

                except Exception as e:
                    logger.error(f"Error cleaning temp directory {temp_dir}: {e}")

    async def optimize_database(self):
        """Optimize database performance"""
        try:
            conn = sqlite3.connect(self.db_path)

            # Run VACUUM to reclaim space
            conn.execute("VACUUM")

            # Update statistics
            conn.execute("ANALYZE")

            conn.commit()
            conn.close()

            logger.info("Database optimization completed")

        except Exception as e:
            logger.error(f"Database optimization failed: {e}")

    async def check_system_health(self) -> Dict[str, Any]:
        """Check system health status"""
        health_status = {
            'status': 'healthy',
            'database_issues': [],
            'data_freshness_issues': [],
            'scheduler_issues': []
        }

        try:
            # Check database connectivity
            conn = sqlite3.connect(self.db_path)

            # Check if tables exist
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            required_tables = ['teams', 'matches', 'players']
            missing_tables = [t for t in required_tables if t not in tables]

            if missing_tables:
                health_status['status'] = 'unhealthy'
                health_status['database_issues'].append(f"Missing tables: {missing_tables}")

            # Check data freshness
            cursor.execute("SELECT MAX(date) FROM matches WHERE status = 'finished'")
            latest_match_date = cursor.fetchone()[0]

            if latest_match_date:
                latest_date = datetime.fromisoformat(latest_match_date)
                if datetime.now() - latest_date > timedelta(days=7):
                    health_status['status'] = 'warning'
                    health_status['data_freshness_issues'].append("Data older than 7 days")
            else:
                health_status['status'] = 'warning'
                health_status['data_freshness_issues'].append("No match data found")

            conn.close()

            # Check scheduler status
            if not self.scheduler.running:
                health_status['status'] = 'unhealthy'
                health_status['scheduler_issues'].append("Scheduler not running")

            # Check last run times
            for job_id, last_run in self.last_run_times.items():
                if datetime.now() - last_run > timedelta(hours=4):
                    health_status['status'] = 'warning'
                    health_status['scheduler_issues'].append(f"Job {job_id} hasn't run recently")

        except Exception as e:
            health_status['status'] = 'unhealthy'
            health_status['database_issues'].append(f"Database connection error: {e}")

        return health_status

    async def run_daily_retraining_job(self):
        """Run daily model retraining job"""
        if self.maintenance_mode:
            logger.warning("Daily retraining job skipped - maintenance mode active")
            return

        job_id = 'daily_retraining'
        logger.info("Starting daily model retraining job")

        try:
            self.last_run_times[job_id] = datetime.now()

            # Run daily retraining
            results = await self.retrainer.run_daily_retraining()

            if results['status'] == 'completed':
                logger.info(f"Daily retraining completed successfully in {results['duration_minutes']:.1f} minutes")

                # Save retraining results
                log_dir = Path("D:/FootballAIPro/logs")
                log_dir.mkdir(parents=True, exist_ok=True)

                results_file = log_dir / f"daily_retraining_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=2)

                await self.update_system_status('daily_retraining', 'success')

            else:
                logger.error(f"Daily retraining failed: {results.get('errors', [])}")
                await self.handle_job_failure(job_id, str(results.get('errors', [])))

        except Exception as e:
            logger.error(f"Daily retraining job failed: {e}")
            await self.handle_job_failure(job_id, str(e))

    async def handle_job_failure(self, job_id: str, error_message: str):
        """Handle job failure"""
        logger.error(f"Job {job_id} failed: {error_message}")

        # Update system status
        await self.update_system_status(job_id, 'failed', error_message)

        # Check if we should enter maintenance mode
        if self.should_enter_maintenance_mode():
            self.maintenance_mode = True
            logger.warning("Entering maintenance mode due to repeated failures")

    async def handle_database_issues(self):
        """Handle database issues"""
        logger.warning("Handling database issues")

        try:
            # Try to reconnect and repair
            conn = sqlite3.connect(self.db_path)
            conn.execute("PRAGMA integrity_check")
            conn.close()

            logger.info("Database integrity check completed")

        except Exception as e:
            logger.error(f"Database repair failed: {e}")

    async def handle_data_freshness_issues(self):
        """Handle data freshness issues"""
        logger.warning("Handling data freshness issues")

        # Force ETL to run immediately
        if not self.maintenance_mode:
            await self.run_etl_job()

    async def update_system_status(self, component: str, status: str, message: str = None):
        """Update system status"""
        try:
            status_file = Path("D:/FootballAIPro/logs/system_status.json")
            status_file.parent.mkdir(parents=True, exist_ok=True)

            # Load existing status or create new
            if status_file.exists():
                with open(status_file, 'r') as f:
                    system_status = json.load(f)
            else:
                system_status = {}

            # Update component status
            system_status[component] = {
                'status': status,
                'message': message,
                'last_updated': datetime.now().isoformat()
            }

            # Save status
            with open(status_file, 'w') as f:
                json.dump(system_status, f, indent=2)

        except Exception as e:
            logger.error(f"Error updating system status: {e}")

    def should_enter_maintenance_mode(self) -> bool:
        """Determine if system should enter maintenance mode"""
        # Simple heuristic: enter maintenance if too many failures
        status_file = Path("D:/FootballAIPro/logs/system_status.json")

        if not status_file.exists():
            return False

        try:
            with open(status_file, 'r') as f:
                system_status = json.load(f)

            # Count recent failures
            failure_count = 0
            for component, status_data in system_status.items():
                if status_data.get('status') == 'failed':
                    failure_count += 1

            # Enter maintenance if more than 3 components failed
            return failure_count > 3

        except Exception:
            return False

    def get_status(self) -> Dict[str, Any]:
        """Get scheduler status"""
        return {
            'scheduler_running': self.scheduler.running,
            'maintenance_mode': self.maintenance_mode,
            'last_run_times': {k: v.isoformat() for k, v in self.last_run_times.items()},
            'jobs': [
                {
                    'id': job.id,
                    'name': job.name,
                    'next_run_time': job.next_run_time.isoformat() if job.next_run_time else None
                }
                for job in self.scheduler.get_jobs()
            ]
        }
