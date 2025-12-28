"""
Configuration module for FootballAI Pro
"""

def load_default_config():
    """Load the default configuration for Omnicore"""
    return {
        "data_sources": {
            "fbref": "https://fbref.com/en/comps/9/Premier-League-Stats",
            "wikipedia": "https://en.wikipedia.org/wiki/Premier_League",
            "fivethirtyeight": "https://projects.fivethirtyeight.com/soccer-predictions/",
            "rss": "https://www.premierleague.com/feeds/news.xml"
        },
        "database": {
            "path": "data/omnicore.db",
            "backup_interval": 3600
        },
        "prediction": {
            "confidence_threshold": 0.6,
            "quantum_enhancement": True
        },
        "logging": {
            "level": "INFO",
            "file": "logs/omnicore.log"
        }
    }