"""
Enhanced Error Handling and Logging for Daily Retraining
Provides comprehensive error handling, logging, and monitoring capabilities
"""

import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import yaml

class RetrainingErrorHandler:
    """Enhanced error handler for retraining operations"""
    
    def __init__(self, config_path: str = "training/daily_retraining_config.yaml"):
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.error_counts = {}
        self.critical_errors = []
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration"""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            # Fallback configuration
            return {
                'logging': {
                    'level': 'INFO',
                    'max_log_files': 10,
                    'max_log_size_mb': 50
                },
                'notifications': {
                    'email': {
                        'enabled': False,
                        'smtp_server': 'smtp.gmail.com',
                        'smtp_port': 587,
                        'sender_email': '',
                        'sender_password': '',
                        'recipient_emails': []
                    }
                },
                'error_handling': {
                    'max_retries': 3,
                    'retry_delay_seconds': 60,
                    'critical_error_threshold': 5
                }
            }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup enhanced logger"""
        logger = logging.getLogger('retraining_error_handler')
        logger.setLevel(getattr(logging, self.config['logging']['level']))
        
        # Create logs directory
        logs_dir = Path("logs/retraining")
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # File handler with rotation
        log_file = logs_dir / "error_handler.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def handle_error(self, error: Exception, context: Dict[str, Any] = None, 
                    critical: bool = False) -> Dict[str, Any]:
        """Handle and log errors with context"""
        error_info = {
            'timestamp': datetime.now().isoformat(),
            'error_type': type(error).__name__,
            'error_message': str(error),
            'traceback': traceback.format_exc(),
            'context': context or {},
            'critical': critical
        }
        
        # Log the error
        if critical:
            self.logger.critical(f"CRITICAL ERROR: {error_info['error_message']}")
            self.critical_errors.append(error_info)
        else:
            self.logger.error(f"ERROR: {error_info['error_message']}")
        
        # Track error counts
        error_type = error_info['error_type']
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
        
        # Check if we need to send notifications
        if critical or self._should_notify(error_type):
            self._send_notification(error_info)
        
        # Save error details
        self._save_error_details(error_info)
        
        return error_info
    
    def _should_notify(self, error_type: str) -> bool:
        """Determine if we should send notifications"""
        threshold = self.config['error_handling']['critical_error_threshold']
        return self.error_counts.get(error_type, 0) >= threshold
    
    def _send_notification(self, error_info: Dict[str, Any]):
        """Send error notification"""
        try:
            email_config = self.config['notifications']['email']
            if not email_config['enabled']:
                return
            
            subject = f"Football AI Retraining Error - {error_info['error_type']}"
            body = self._format_error_email(error_info)
            
            msg = MIMEMultipart()
            msg['From'] = email_config['sender_email']
            msg['Subject'] = subject
            msg.attach(MIMEText(body, 'html'))
            
            # Send to all recipients
            with smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port']) as server:
                server.starttls()
                server.login(email_config['sender_email'], email_config['sender_password'])
                
                for recipient in email_config['recipient_emails']:
                    msg['To'] = recipient
                    server.send_message(msg)
                    del msg['To']
            
            self.logger.info(f"Error notification sent for {error_info['error_type']}")
            
        except Exception as e:
            self.logger.error(f"Failed to send error notification: {e}")
    
    def _format_error_email(self, error_info: Dict[str, Any]) -> str:
        """Format error information for email"""
        return f"""
        <html>
        <body>
        <h2>Football AI Retraining Error Report</h2>
        <p><strong>Timestamp:</strong> {error_info['timestamp']}</p>
        <p><strong>Error Type:</strong> {error_info['error_type']}</p>
        <p><strong>Error Message:</strong> {error_info['error_message']}</p>
        <p><strong>Critical:</strong> {error_info['critical']}</p>
        
        <h3>Context:</h3>
        <pre>{json.dumps(error_info['context'], indent=2)}</pre>
        
        <h3>Traceback:</h3>
        <pre>{error_info['traceback']}</pre>
        </body>
        </html>
        """
    
    def _save_error_details(self, error_info: Dict[str, Any]):
        """Save error details to file"""
        try:
            error_file = Path("logs/retraining") / f"error_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(error_file, 'w') as f:
                json.dump(error_info, f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save error details: {e}")
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of errors"""
        return {
            'total_errors': sum(self.error_counts.values()),
            'error_counts_by_type': self.error_counts.copy(),
            'critical_errors_count': len(self.critical_errors),
            'recent_critical_errors': self.critical_errors[-5:] if self.critical_errors else []
        }
    
    def reset_error_counts(self):
        """Reset error counts (useful for daily resets)"""
        self.error_counts.clear()
        self.critical_errors.clear()
        self.logger.info("Error counts reset")

class RetrainingMonitor:
    """Monitor retraining performance and health"""
    
    def __init__(self):
        self.metrics = {
            'start_time': None,
            'end_time': None,
            'duration_minutes': 0,
            'memory_usage_mb': 0,
            'cpu_usage_percent': 0,
            'data_samples_processed': 0,
            'models_trained': 0,
            'validation_accuracy': 0
        }
        
    def start_monitoring(self):
        """Start monitoring session"""
        self.metrics['start_time'] = datetime.now()
        
    def end_monitoring(self):
        """End monitoring session"""
        self.metrics['end_time'] = datetime.now()
        if self.metrics['start_time']:
            duration = self.metrics['end_time'] - self.metrics['start_time']
            self.metrics['duration_minutes'] = duration.total_seconds() / 60
    
    def update_metric(self, key: str, value: Any):
        """Update a specific metric"""
        if key in self.metrics:
            self.metrics[key] = value
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get performance report"""
        return {
            'performance_metrics': self.metrics.copy(),
            'timestamp': datetime.now().isoformat(),
            'status': 'healthy' if self._is_healthy() else 'warning'
        }
    
    def _is_healthy(self) -> bool:
        """Check if performance is healthy"""
        # Define health thresholds
        max_duration_minutes = 30
        min_accuracy = 0.6
        
        return (
            self.metrics['duration_minutes'] < max_duration_minutes and
            self.metrics['validation_accuracy'] > min_accuracy
        )