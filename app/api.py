"""
API Module - FastAPI endpoints for football analytics system
"""

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Body
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import sqlite3
import pandas as pd
import json
import logging
from datetime import datetime, timedelta, date
from typing import Dict, List, Any, Optional
import uuid
from pathlib import Path
import os
from dotenv import load_dotenv
import zipfile
import sys
from collections import deque
from .etl import FootballETL
from .metrics import FootballMetrics
from .predict import FootballPredictor
from OmniCore.footballai.training.daily_retrainer import DailyRetrainer
# Load .env from project root to make secrets available without global env variables
try:
    _project_root = Path(__file__).resolve().parents[1]
    load_dotenv(dotenv_path=_project_root / ".env", override=False)
except Exception:
    pass

logger = logging.getLogger(__name__)

# ---- Safe conversion helpers (guard None/Unknown for static analyzers and runtime) ----


def safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    """Best-effort convert to int. Returns default (None by default) on failure.
    Accepts numbers and numeric strings; gracefully handles None/Unknown values.
    """
    try:
        if val is None:
            return default
        if isinstance(val, bool):  # bool is int-compatible
            return int(val)
        if isinstance(val, (int,)):
            return int(val)
        if isinstance(val, float):
            # Guard NaN
            try:
                return int(val)
            except Exception:
                return default
        s = str(val).strip()
        if s == "":
            return default
        # Handle strings like "3" or "3.0"
        try:
            return int(float(s))
        except Exception:
            return default
    except Exception:
        return default


def safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """Best-effort convert to float; returns default on failure."""
    try:
        if val is None:
            return default
        return float(val)
    except Exception:
        try:
            s = str(val).strip()
            return float(s) if s != "" else default
        except Exception:
            return default

# Redact sensitive values in logs (tokens/keys/secrets)


class RedactFilter(logging.Filter):
    def __init__(self, secrets: List[str]):
        super().__init__()
        # Keep only reasonably long non-empty strings
        self.secrets = [s for s in secrets if isinstance(s, str) and len(s) >= 8]

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            redacted = msg
            for s in self.secrets:
                if s and s in redacted:
                    redacted = redacted.replace(s, "***REDACTED***")
            # If changes were made, update record
            if redacted != msg:
                record.msg = redacted
                record.args = ()
        except Exception:
            # Never block logging; fail open
            pass
        return True


def _collect_sensitive_values() -> List[str]:
    try:
        candidates = []
        for k, v in os.environ.items():
            key_upper = k.upper()
            if any(p in key_upper for p in ["TOKEN", "KEY", "SECRET", "PASS", "PASSWORD", "AUTH", "BEARER"]):
                if v:
                    candidates.append(v)
        # Include common variable names explicitly
        for name in ["GITHUB_TOKEN", "OPENAI_API_KEY", "OMNICORE_API_KEY", "HUGGINGFACE_API_KEY"]:
            val = os.environ.get(name)
            if val:
                candidates.append(val)
        # Optional extra patterns provided by user
        extra = os.environ.get("FOOTBALL_API_REDACT_PATTERNS", "")
        for part in extra.split(","):
            part = part.strip()
            if part:
                candidates.append(part)
        return list(set(candidates))
    except Exception:
        return []

# Apply filter to common loggers


_redact_filter = RedactFilter(_collect_sensitive_values())
logging.getLogger(__name__).addFilter(_redact_filter)
logging.getLogger("uvicorn").addFilter(_redact_filter)
logging.getLogger("uvicorn.access").addFilter(_redact_filter)

LOG_BUFFER = deque(maxlen=1000)


class RecentLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            LOG_BUFFER.append({
                "timestamp": datetime.now().isoformat(),
                "level": record.levelname,
                "name": record.name,
                "message": msg[:500],
            })
        except Exception:
            pass


_recent_handler = RecentLogHandler()
_recent_handler.setLevel(logging.INFO)
_recent_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
logging.getLogger().addHandler(_recent_handler)
logging.getLogger("uvicorn").addHandler(_recent_handler)
logging.getLogger("uvicorn.access").addHandler(_recent_handler)

app = FastAPI(
    title="Football Analytics API",
    description="Advanced football analytics and predictions system",
    version="1.0.0"
)
try:
    from .fixtures_api import router as fixtures_router  # noqa: E402
    app.include_router(fixtures_router)
except Exception:
    pass

from .fixtures_api import router as fixtures_router  # noqa: E402
app.include_router(fixtures_router)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets (serve UI)
try:
    STATIC_DIR = Path("D:/FootballAIPro/static")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
        logger.info(f"Mounted static directory at /static -> {STATIC_DIR}")
    else:
        logger.warning(f"Static directory not found at {STATIC_DIR}; UI pages may not be available")
except Exception as e:
    logger.warning(f"Failed to mount static files: {e}")

# Base directories for data and exports
# Use explicit Windows paths with environment override to avoid NameError in endpoints
try:
    BASE_DIR = Path(os.environ.get("FOOTBALL_BASE_DIR", "D:/FootballAIPro")).resolve()
except Exception:
    BASE_DIR = Path("D:/FootballAIPro").resolve()


# Dashboard settings toggle via env


def _resolve_dashboard_page(override: Optional[str] = None) -> Path:
    """Resolve which dashboard page to serve based on env FOOTBALL_DASHBOARD_PAGE.
    Supported values: 'index', 'dashboard', 'enhanced' -> corresponding .html in static dir.
    Default: 'index'. Fallbacks: dashboard.html, then index.html if selected page missing.
    """
    selected = (override or os.environ.get("FOOTBALL_DASHBOARD_PAGE", "index")).strip().lower()
    mapping = {
        "index": "index.html",
        "dashboard": "dashboard.html",
        "enhanced": "enhanced_dashboard.html",
        # allow explicit file names too
        "index.html": "index.html",
        "dashboard.html": "dashboard.html",
        "enhanced_dashboard.html": "enhanced_dashboard.html",
    }
    filename = mapping.get(selected, "index.html")
    primary = STATIC_DIR / filename
    if primary.exists():
        return primary
    # Fallbacks
    for fname in ("dashboard.html", "index.html"):
        alt = STATIC_DIR / fname
        if alt.exists():
            logger.warning(f"Selected dashboard page '{filename}' not found; falling back to '{fname}'")
            return alt
    # If nothing found, return non-existent path; caller will 404
    return primary


@app.get("/web")
async def get_web_dashboard(
    page: Optional[str] = Query(None, description="Override dashboard page: index|dashboard|enhanced or explicit .html")
):
    """Serve the selected dashboard page based on env toggle."""
    page_path = _resolve_dashboard_page(page)
    if not page_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard page not found. Ensure static assets are available.")
    try:
        with open(page_path, "r", encoding="utf-8") as f:
            html = f.read()
        return HTMLResponse(content=html, status_code=200)
    except Exception as e:
        logger.error(f"Failed to read dashboard page {page_path}: {e}")
        raise HTTPException(status_code=500, detail="Failed to load dashboard page")

# Global instances
etl = FootballETL()
metrics = FootballMetrics()
predictor = FootballPredictor()

try:
    from OmniCore.core.omnicore import Omnicore as _Omnicore
    _omnicore = _Omnicore({})
except Exception:
    _omnicore = None
# Initialize DailyRetrainer lazily to avoid startup failures due to missing config; do not instantiate at import time
retrainer = None
_RETRAINER_AVAILABLE = False


def get_retrainer() -> Optional[DailyRetrainer]:
    global retrainer, _RETRAINER_AVAILABLE
    if retrainer is not None:
        return retrainer
    try:
        retrainer = DailyRetrainer()
        _RETRAINER_AVAILABLE = True
        logger.info("DailyRetrainer initialized (lazy)")
        return retrainer
    except Exception as e:
        logger.warning(f"DailyRetrainer unavailable (lazy init failed): {e}")
        retrainer = None
        _RETRAINER_AVAILABLE = False
        return None


# Consolidated database path (with legacy fallback)
try:
    # Ensure project app path is available for import
    sys.path.append('D:\\FootballAIPro\\app')
    # Add FootballAIPro root paths so shared modules like omnicore_ai_agent and ollama_ai can be imported
    for p in [
        'D:\\FootballAIPro',
        'D:\\FootballAIPro\\src',
    ]:
        if p not in sys.path:
            sys.path.append(p)
    # Provide sane defaults for local AI services if not already configured
    os.environ.setdefault('OLLAMA_HOST', os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434'))
    # Optional Omnicore configuration can be added here; leaving as passthrough to environment
    # Prefer the consolidated FootballAIPro database_config module
    try:
        from app.database_config import get_database_path, ensure_standard_views  # type: ignore
    except Exception:
        # Fallback to explicit package path if running under different imports
        from FootballAIPro.app.database_config import get_database_path, ensure_standard_views  # type: ignore

    DB_PATH = get_database_path()
    try:
        ensure_standard_views()
        logger.info(f"Ensured standard views; API using consolidated database path: {DB_PATH}")
    except Exception as _evs:
        logger.warning(f"Failed to ensure standard views (continuing). DB path: {DB_PATH}. Reason: {_evs}")
except Exception as e:
    DB_PATH = "D:/FootballAIPro/data/football.db"
    logger.warning(f"API falling back to legacy database path: {DB_PATH} (reason: {e})")

# Detect schema column names to support legacy and consolidated variants
TEAM_NAME_COL = 'team_name'
TEAM_ID_COL = 'team_id'
MATCH_ID_COL = 'match_id'
MATCH_DATE_COL = 'date'


def _detect_schema_columns() -> None:
    global TEAM_NAME_COL, TEAM_ID_COL, MATCH_ID_COL, MATCH_DATE_COL
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()
            # Teams columns
            cur.execute("PRAGMA table_info(teams)")
            team_cols = [row[1] for row in cur.fetchall()]
            if 'name' in team_cols:
                TEAM_NAME_COL = 'name'
            if 'id' in team_cols:
                TEAM_ID_COL = 'id'
            # Matches columns
            cur.execute("PRAGMA table_info(matches)")
            match_cols = [row[1] for row in cur.fetchall()]
            if 'id' in match_cols:
                MATCH_ID_COL = 'id'
            if 'match_date' in match_cols:
                MATCH_DATE_COL = 'match_date'
            elif 'date' in match_cols:
                MATCH_DATE_COL = 'date'
        logger.info(
            f"API schema detection: TEAM_NAME_COL={TEAM_NAME_COL}, "
            f"TEAM_ID_COL={TEAM_ID_COL}, MATCH_ID_COL={MATCH_ID_COL}, MATCH_DATE_COL={MATCH_DATE_COL}"
        )
    except Exception as e:
        logger.warning(f"Schema detection failed, using defaults: {e}")


# Perform detection at startup
_detect_schema_columns()


@app.get("/")
async def root():
    """Root route: redirect to /web with minimal fallback information."""
    try:
        return RedirectResponse(url="/web", status_code=307)
    except Exception:
        # Fallback JSON if redirect not possible
        return {
            "name": "Football Analytics API",
            "version": "1.0.0",
            "status": "running",
            "timestamp": datetime.now().isoformat(),
            "endpoints": {
                "health": "/health",
                "healthz": "/healthz",
                "readyz": "/readyz",
                "teams": "/teams",
                "matches": "/matches",
                "predictions": "/predictions",
                "metrics": "/metrics",
                "reports": "/reports",
                "diagnostic": "/diagnostic",
                "workflow": "/workflow",
                "dashboard": "/dashboard",
                "web": "/web"
            }
        }


@app.get("/diagnostic")
async def diagnostic_page():
    """Serve a diagnostic HTML page if available; otherwise simple inline page."""
    try:
        diag_path = STATIC_DIR / "diagnostic.html"
        if diag_path.exists():
            with open(diag_path, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read(), status_code=200)
        # Inline fallback
        html = """
        <html><head><title>Diagnostic</title></head>
        <body>
        <h1>Diagnostic</h1>
        <ul>
          <li><a href='/healthz'>/healthz</a></li>
          <li><a href='/readyz'>/readyz</a></li>
          <li><a href='/api/dashboard/predictions/aggregated'>Aggregated Predictions</a></li>
        </ul>
        </body></html>
        """
        return HTMLResponse(content=html, status_code=200)
    except Exception as e:
        logger.error(f"Failed to serve diagnostic page: {e}")
        raise HTTPException(status_code=500, detail="Failed to load diagnostic page")


@app.get("/logs/recent")
async def logs_recent(limit: int = Query(200, ge=1, le=1000)):
    try:
        items = list(LOG_BUFFER)[-limit:]
        return {"logs": items, "count": len(items), "timestamp": datetime.now().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/workflow")
async def workflow_status():
    """Unified system status: DB, Omnicore, UI. Lightweight readiness overview."""
    status: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "components": {},
    }
    # DB status
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM teams")
            team_count = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM matches")
            match_count = int(cur.fetchone()[0])
        status["components"]["database"] = {
            "status": "ok",
            "teams": team_count,
            "matches": match_count,
        }
    except Exception as e:
        status["components"]["database"] = {"status": "error", "error": str(e)}

    # Omnicore health
    try:
        core = getattr(_ai_agent, "core", None)
        if _ADMIN_AGENT_AVAILABLE and _ai_agent and core and hasattr(core, "get_health_status"):
            oc_health = core.get_health_status()
            status["components"]["omnicore"] = oc_health
        else:
            status["components"]["omnicore"] = {"status": "unavailable"}
    except Exception as e:
        status["components"]["omnicore"] = {"status": "error", "error": str(e)}

    # UI availability
    try:
        ui_ok = _resolve_dashboard_page().exists()
        status["components"]["ui"] = {"status": "ok" if ui_ok else "missing"}
    except Exception as e:
        status["components"]["ui"] = {"status": "error", "error": str(e)}

    return status


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check database connection
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM teams")
        team_count = cursor.fetchone()[0]
        conn.close()

        # Check recent data freshness
        reports_dir = Path("D:/FootballAIPro/reports")
        latest_report = None
        if reports_dir.exists():
            report_dirs = [d for d in reports_dir.iterdir() if d.is_dir()]
            if report_dirs:
                latest_report = max(report_dirs).name

        return {
            "status": "healthy",
            "database": {
                "connected": True,
                "teams": team_count
            },
            "latest_report": latest_report,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


@app.get("/teams")
async def get_teams(
    league: Optional[str] = Query(None, description="Filter by league"),
    limit: int = Query(100, ge=1, le=1000)
):
    """Get teams with optional league filtering"""
    try:
        conn = sqlite3.connect(DB_PATH)

        query = "SELECT * FROM teams"
        params = []

        if league:
            query += " WHERE league = ?"
            params.append(league)

        query += f" ORDER BY {TEAM_NAME_COL} LIMIT ?"
        params.append(limit)

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if df.empty:
            return {"teams": [], "count": 0}

        teams = df.to_dict('records')

        # Add recent metrics for each team (guard None/Unknown team IDs)
        for team in teams:
            raw_tid = team.get(TEAM_ID_COL, team.get('team_id'))
            tid = safe_int(raw_tid, None)
            metrics_data = metrics.compute_rolling_metrics(int(tid), 30) if tid is not None else {}
            team['recent_metrics'] = metrics_data

        return {
            "teams": teams,
            "count": len(teams),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error fetching teams: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/healthz")
async def healthz():
    """Simple health endpoint for liveness probes."""
    return {"status": "ok", "service": "football-api", "timestamp": datetime.now().isoformat()}


@app.get("/readyz")
async def readyz():
    """Readiness probe: checks DB availability and static UI presence."""
    checks = {"db": False, "static": False}
    # DB check: simple select from teams
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='teams'")
            has_teams = cur.fetchone() is not None
            if has_teams:
                pd.read_sql_query("SELECT COUNT(*) as c FROM teams", conn)
            checks["db"] = True
    except Exception:
        checks["db"] = False

    # Static check
    try:
        page_path = _resolve_dashboard_page()
        checks["static"] = page_path.exists()
    except Exception:
        checks["static"] = False

    status = "ready" if all(checks.values()) else "not_ready"
    return {"status": status, "checks": checks, "timestamp": datetime.now().isoformat()}


@app.get("/monitoring/code-index")
async def monitoring_code_index():
    from pathlib import Path
    import json
    try:
        if _omnicore and hasattr(_omnicore, "get_code_index_summary"):
            res = _omnicore.get_code_index_summary()
            return JSONResponse(content=res)
        p = Path("D:/outputs/dashboard/code_index_summary.json")
        if p.exists():
            return JSONResponse(content=json.loads(p.read_text(encoding="utf-8")))
        raise HTTPException(status_code=404, detail="code index summary not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/monitoring/latest")
async def monitoring_latest():
    from pathlib import Path
    import json
    try:
        if _omnicore and hasattr(_omnicore, "get_monitoring_latest"):
            res = _omnicore.get_monitoring_latest()
            return JSONResponse(content=res)
        p = Path("D:/outputs/dashboard/monitoring_latest.json")
        if p.exists():
            return JSONResponse(content=json.loads(p.read_text(encoding="utf-8")))
        raise HTTPException(status_code=404, detail="monitoring latest not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/monitoring/history")
async def monitoring_history(limit: int = Query(200, ge=1, le=5000)):
    from pathlib import Path
    import json
    try:
        if _omnicore and hasattr(_omnicore, "get_monitoring_history"):
            res = _omnicore.get_monitoring_history(limit)
            return JSONResponse(content=res)
        p = Path("D:/outputs/dashboard/monitoring_history.jsonl")
        items = []
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                lines = f.readlines()
            for line in lines[-limit:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except Exception:
                    continue
        return JSONResponse(content={"items": items, "count": len(items), "timestamp": datetime.now().isoformat()})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/matches")
async def get_matches(
    league: Optional[str] = Query(None, description="Filter by league"),
    status: Optional[str] = Query(None, description="Filter by status (scheduled, finished, live)"),
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    limit: int = Query(100, ge=1, le=1000)
):
    """Get matches with various filtering options"""
    try:
        conn = sqlite3.connect(DB_PATH)

        query = f'''
            SELECT m.*,
                   ht.{TEAM_NAME_COL} as home_team_name,
                   at.{TEAM_NAME_COL} as away_team_name,
                   m.{MATCH_DATE_COL} AS match_date
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE 1=1
        '''
        params = []
        # Detect optional columns to avoid errors on legacy schemas
        cur = conn.cursor()
        try:
            cur.execute("PRAGMA table_info(matches)")
            match_cols = [row[1] for row in cur.fetchall()]
        except Exception:
            match_cols = []
        has_status_col = 'status' in match_cols

        if league:
            query += " AND m.league = ?"
            params.append(league)

        if status:
            if has_status_col:
                query += " AND m.status = ?"
                params.append(status)
            else:
                logger.warning("Status filter requested but matches table has no 'status' column; ignoring.")

        if date_from:
            query += f" AND m.{MATCH_DATE_COL} >= ?"
            params.append(date_from)

        if date_to:
            query += f" AND m.{MATCH_DATE_COL} <= ?"
            params.append(date_to)

        query += f" ORDER BY m.{MATCH_DATE_COL} DESC LIMIT ?"
        params.append(limit)

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if df.empty:
            return {
                "matches": [],
                "count": 0,
                "timestamp": datetime.now().isoformat()
            }

        matches = df.to_dict('records')

        return {
            "matches": matches,
            "count": len(matches),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error fetching matches: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/matches/recent")
async def get_recent_matches(
    days: int = Query(7, ge=1, le=365),
    limit: int = Query(20, ge=1, le=1000)
):
    """Return matches from the last N days (default 7), newest first."""
    try:
        conn = sqlite3.connect(DB_PATH)
        query = f'''
            SELECT m.*,
                   ht.{TEAM_NAME_COL} as home_team_name,
                   at.{TEAM_NAME_COL} as away_team_name,
                   m.{MATCH_DATE_COL} AS match_date
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE m.{MATCH_DATE_COL} >= date('now', ?)
            ORDER BY m.{MATCH_DATE_COL} DESC
            LIMIT ?
        '''
        params = [f'-{days} days', limit]
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        matches = df.to_dict('records') if not df.empty else []
        return {
            "matches": matches,
            "count": len(matches),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error fetching recent matches: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/fixtures/upcoming")
async def get_upcoming_fixtures(
    days: int = Query(7, ge=1, le=365),
    limit: int = Query(50, ge=1, le=1000)
):
    """Return upcoming fixtures in the next N days (default 7)."""
    try:
        conn = sqlite3.connect(DB_PATH)
        # Detect optional columns to avoid errors on legacy schemas
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(matches)")
        cols = [row[1] for row in cur.fetchall()]
        has_league = 'league' in cols
        has_venue = 'venue' in cols
        has_status = 'status' in cols

        select_league = "m.league AS league" if has_league else "NULL AS league"
        select_venue = "m.venue AS venue" if has_venue else "NULL AS venue"
        status_filter = "AND m.status = 'scheduled'" if has_status else ""

        query = f'''
            SELECT m.{MATCH_ID_COL} AS match_id,
                   ht.{TEAM_NAME_COL} AS home_team_name,
                   at.{TEAM_NAME_COL} AS away_team_name,
                   m.{MATCH_DATE_COL} AS date,
                   {select_league},
                   {select_venue}
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE m.{MATCH_DATE_COL} >= date('now')
              AND m.{MATCH_DATE_COL} <= date('now', ?)
              {status_filter}
            ORDER BY m.{MATCH_DATE_COL} ASC
            LIMIT ?
        '''
        params = [f'+{days} days', limit]
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        fixtures = df.to_dict('records') if not df.empty else []
        return {
            "fixtures": fixtures,
            "count": len(fixtures),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error fetching upcoming fixtures: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/fixtures/today")
async def get_today_fixtures(
    limit: int = Query(200, ge=1, le=5000)
):
    """Return all fixtures scheduled for today (local date), including league and venue when available."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(matches)")
        cols = [row[1] for row in cur.fetchall()]
        has_league = 'league' in cols
        has_venue = 'venue' in cols
        has_status = 'status' in cols
        has_kickoff = 'kickoff_utc' in cols

        select_league = "m.league AS league" if has_league else "NULL AS league"
        select_venue = "m.venue AS venue" if has_venue else "NULL AS venue"
        select_kickoff = "m.kickoff_utc AS kickoff_utc" if has_kickoff else f"m.{MATCH_DATE_COL} AS kickoff_utc"
        status_filter = "AND m.status = 'scheduled'" if has_status else ""

        query = f'''
            SELECT m.{MATCH_ID_COL} AS match_id,
                   ht.{TEAM_NAME_COL} AS home_team_name,
                   at.{TEAM_NAME_COL} AS away_team_name,
                   m.{MATCH_DATE_COL} AS match_date,
                   {select_league},
                   {select_venue},
                   {select_kickoff}
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE date(m.{MATCH_DATE_COL}) = date('now')
              {status_filter}
            ORDER BY datetime(m.{MATCH_DATE_COL}) ASC
            LIMIT ?
        '''
        params = [limit]
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        fixtures = df.to_dict('records') if not df.empty else []
        return {
            "fixtures": fixtures,
            "count": len(fixtures),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error fetching today's fixtures: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------------------------------------------------------
# Data Export: bundle last-N-days matches and next-N-days predictions & fixtures
# ---------------------------------------------------------------------------


@app.get("/data/recent/export")
async def export_recent_bundle(
    days_back: int = Query(7, ge=1, le=365),
    days_ahead: int = Query(7, ge=1, le=365),
    include_fixtures: bool = Query(True),
    verified_only: bool = Query(True),
    min_citations: int = Query(2, ge=0, le=10),
):
    """
    Bundle the following into a single ZIP for downstream AI/Agent/Prediction workflows:
    - Last N days of matches (JSON + CSV)
    - Next N days of fixtures (optional; JSON + CSV)
    - Next N days predictions from internal model (JSON + CSV)
    - Next N days verified-unified predictions (JSON + CSV)

    Returns a ZIP FileResponse. Safe on legacy schemas via dynamic column detection.
    """
    try:
        export_root = Path(BASE_DIR) / "exports"
        export_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        work_dir = export_root / f"recent_export_{timestamp}"
        work_dir.mkdir(parents=True, exist_ok=True)

        # Connect and detect optional columns for compatibility
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(matches)")
        cols = [row[1] for row in cur.fetchall()]
        has_league = 'league' in cols
        has_venue = 'venue' in cols
        select_league = "m.league AS league" if has_league else "NULL AS league"
        select_venue = "m.venue AS venue" if has_venue else "NULL AS venue"

        # 1) Last N days matches
        query_recent = f'''
            SELECT m.{MATCH_ID_COL} AS match_id,
                   ht.{TEAM_NAME_COL} AS home_team_name,
                   at.{TEAM_NAME_COL} AS away_team_name,
                   m.{MATCH_DATE_COL} AS match_date,
                   {select_league},
                   {select_venue}
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE m.{MATCH_DATE_COL} >= date('now', ?)
            ORDER BY m.{MATCH_DATE_COL} DESC
        '''
        df_recent = pd.read_sql_query(query_recent, conn, params=[f'-{days_back} days'])
        recent_json_path = work_dir / f"last{days_back}days_matches.json"
        recent_csv_path = work_dir / f"last{days_back}days_matches.csv"
        if df_recent.empty:
            recent_json_path.write_text("[]", encoding="utf-8")
            recent_csv_path.write_text("match_id,home_team_name,away_team_name,match_date,league,venue\n", encoding="utf-8")
        else:
            df_recent.to_json(recent_json_path, orient='records', indent=2)
            df_recent.to_csv(recent_csv_path, index=False)

        # 2) Next N days fixtures (optional)
        if include_fixtures:
            query_fx = f'''
                SELECT m.{MATCH_ID_COL} AS match_id,
                       ht.{TEAM_NAME_COL} AS home_team_name,
                       at.{TEAM_NAME_COL} AS away_team_name,
                       m.{MATCH_DATE_COL} AS date,
                       {select_league},
                       {select_venue}
                FROM matches m
                JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
                JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
                WHERE m.{MATCH_DATE_COL} >= date('now')
                  AND m.{MATCH_DATE_COL} <= date('now', ?)
                ORDER BY m.{MATCH_DATE_COL} ASC
            '''
            df_fx = pd.read_sql_query(query_fx, conn, params=[f'+{days_ahead} days'])
            fx_json_path = work_dir / f"next{days_ahead}days_fixtures.json"
            fx_csv_path = work_dir / f"next{days_ahead}days_fixtures.csv"
            if df_fx.empty:
                fx_json_path.write_text("[]", encoding="utf-8")
                fx_csv_path.write_text("match_id,home_team_name,away_team_name,date,league,venue\n", encoding="utf-8")
            else:
                df_fx.to_json(fx_json_path, orient='records', indent=2)
                df_fx.to_csv(fx_csv_path, index=False)

        # Close DB for safety before prediction generation
        conn.close()

        # 3) Next N days predictions (internal model endpoint)
        # Reuse predictor instance already initialized in app
        try:
            internal_preds = predictor.predict_upcoming_matches(days_ahead=days_ahead)
        except Exception as pe:
            logger.warning(f"Internal predictor failed: {pe}")
            internal_preds = []
        pred_int_json = work_dir / f"next{days_ahead}days_predictions_internal.json"
        pred_int_csv = work_dir / f"next{days_ahead}days_predictions_internal.csv"
        if internal_preds:
            pred_int_json.write_text(json.dumps(internal_preds, indent=2), encoding="utf-8")
            try:
                df_pred_int = pd.json_normalize(internal_preds)
                df_pred_int.to_csv(pred_int_csv, index=False)
            except Exception as ce:
                logger.warning(f"Failed to flatten internal predictions to CSV: {ce}")
                pred_int_csv.write_text("", encoding="utf-8")
        else:
            pred_int_json.write_text("[]", encoding="utf-8")
            pred_int_csv.write_text("", encoding="utf-8")

        # 4) Verified unified predictions (JSONL ingest via existing endpoint logic)
        # We will call the function that powers /api/predictions/unified to avoid duplication.
        # Since that logic is inside an endpoint, we replicate minimal reading/filtering here safely.
        unified_items = []
        try:
            # Attempt to reuse the same files and filtering logic
            # Locate daily JSONL files mentioned in unified endpoint implementation
            data_dir = Path(BASE_DIR) / "data"
            jsonl_files = sorted(list(data_dir.glob("predictions_*.jsonl")))
            cutoff_start = datetime.now().date()
            cutoff_end = cutoff_start + timedelta(days=days_ahead)
            for fp in jsonl_files:
                with fp.open('r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            # Basic required fields
                            dt_str = rec.get('match_date') or rec.get('date')
                            if not dt_str:
                                continue
                            try:
                                d = datetime.fromisoformat(dt_str).date()
                            except Exception:
                                # try YYYY-MM-DD
                                try:
                                    d = datetime.strptime(dt_str[:10], "%Y-%m-%d").date()
                                except Exception:
                                    continue
                            if not (cutoff_start <= d <= cutoff_end):
                                continue
                            citations = int(rec.get('citations', 0))
                            if verified_only and citations < min_citations:
                                continue
                            conf = float(rec.get('confidence', 0.0))
                            rec['confidence'] = conf
                            unified_items.append(rec)
                        except Exception:
                            continue
        except Exception as ue:
            logger.warning(f"Unified predictions collection failed: {ue}")
            unified_items = []

        unified_json = work_dir / f"next{days_ahead}days_predictions_unified_verified.json"
        unified_csv = work_dir / f"next{days_ahead}days_predictions_unified_verified.csv"
        if unified_items:
            unified_json.write_text(json.dumps(unified_items, indent=2), encoding="utf-8")
            try:
                df_unified = pd.json_normalize(unified_items)
                df_unified.to_csv(unified_csv, index=False)
            except Exception as ce:
                logger.warning(f"Failed to flatten unified predictions to CSV: {ce}")
                unified_csv.write_text("", encoding="utf-8")
        else:
            unified_json.write_text("[]", encoding="utf-8")
            unified_csv.write_text("", encoding="utf-8")

        # Write a small README/manifest with counts
        try:
            manifest = {
                "generated_at": datetime.now().isoformat(),
                "params": {
                    "days_back": days_back,
                    "days_ahead": days_ahead,
                    "include_fixtures": include_fixtures,
                    "verified_only": verified_only,
                    "min_citations": min_citations,
                },
                "counts": {
                    "matches_recent": int(df_recent.shape[0]) if 'df_recent' in locals() else 0,
                    "fixtures_next": int(df_fx.shape[0]) if include_fixtures and 'df_fx' in locals() else 0,
                    "predictions_internal": len(internal_preds) if internal_preds else 0,
                    "predictions_unified_verified": len(unified_items) if unified_items else 0,
                }
            }
            (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception as me:
            logger.warning(f"Failed to write manifest: {me}")

        # Build ZIP
        zip_path = export_root / f"recent_export_{timestamp}.zip"
        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for p in work_dir.iterdir():
                zf.write(p, arcname=p.name)

        return FileResponse(str(zip_path), filename=zip_path.name, media_type="application/zip")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error building export bundle: {e}")
        raise HTTPException(status_code=500, detail=f"Export bundle failed: {e}")

# ---------------------------------------------------------------------------
# Unified verified predictions endpoint (JSONL ingest)
# ---------------------------------------------------------------------------


@app.get("/api/predictions/unified")
async def get_unified_verified_predictions(
    days_ahead: int = Query(7, ge=1, le=365),
    verified_only: bool = Query(True),
    min_citations: int = Query(2, ge=0, le=10),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    competition: Optional[str] = Query(None),
    team: Optional[str] = Query(None),
):
    """
    Return unified predictions aggregated from daily JSONL files under BASE_DIR/data.
    Filters:
    - days_ahead: include records with match_date within [today, today + days_ahead]
    - verified_only + min_citations: require citations >= min_citations if verified_only
    - min_confidence: require confidence >= min_confidence
    - competition: optional substring filter against competition/league fields
    - team: optional substring filter against home/away team names

    Response schema:
    { items: [...], count: <int>, timestamp: <iso> }
    """
    try:
        data_dir = BASE_DIR / "data"
        if not data_dir.exists():
            logger.warning(f"Unified predictions data directory not found: {data_dir}")
        jsonl_files = sorted(list(data_dir.glob("predictions_*.jsonl")))
        # Also accept .json files for compatibility
        json_files = sorted(list(data_dir.glob("predictions_*.json")))

        cutoff_start = datetime.now().date()
        cutoff_end = cutoff_start + timedelta(days=days_ahead)
        comp_filter = (competition or "").strip().lower()
        team_filter = (team or "").strip().lower()

        items: List[Dict[str, Any]] = []

        def _date_ok(val: Any) -> Optional[date]:
            if not val:
                return None
            try:
                return datetime.fromisoformat(str(val)).date()
            except Exception:
                try:
                    return datetime.strptime(str(val)[:10], "%Y-%m-%d").date()
                except Exception:
                    return None

        def _passes_filters(rec: Dict[str, Any]) -> bool:
            d = _date_ok(rec.get("match_date") or rec.get("date"))
            if not d or not (cutoff_start <= d <= cutoff_end):
                return False
            citations_raw = rec.get("citations")
            citations = (len(citations_raw) if isinstance(citations_raw, list) else (safe_int(citations_raw, 0) or 0))
            if verified_only and citations < min_citations:
                return False
            conf_val = rec.get("confidence", rec.get("confidence_score", 0.0))
            conf = safe_float(conf_val, 0.0) or 0.0
            if conf < min_confidence:
                return False
            # competition/league filter
            if comp_filter:
                comp_val = str(rec.get("competition") or rec.get("league") or "").lower()
                if comp_filter not in comp_val:
                    return False
            # team filter
            if team_filter:
                ht = str(rec.get("home_team_name") or rec.get("home_team") or "").lower()
                at = str(rec.get("away_team_name") or rec.get("away_team") or "").lower()
                if team_filter not in ht and team_filter not in at:
                    return False
            return True

        # Read JSONL files
        for fp in jsonl_files:
            try:
                with fp.open("r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            if _passes_filters(rec):
                                # Normalize confidence key
                                if "confidence_score" in rec and "confidence" not in rec:
                                    rec["confidence"] = safe_float(rec.get("confidence_score"), 0.0) or 0.0
                                items.append(rec)
                        except Exception:
                            continue
            except Exception as e:
                logger.warning(f"Failed reading {fp}: {e}")

        # Read JSON files (array-based)
        for fp in json_files:
            try:
                raw = fp.read_text(encoding="utf-8")
                arr = json.loads(raw)
                if isinstance(arr, list):
                    for rec in arr:
                        try:
                            if isinstance(rec, dict) and _passes_filters(rec):
                                if "confidence_score" in rec and "confidence" not in rec:
                                    rec["confidence"] = safe_float(rec.get("confidence_score"), 0.0) or 0.0
                                items.append(rec)
                        except Exception:
                            continue
            except Exception as e:
                logger.warning(f"Failed reading JSON file {fp}: {e}")

        return JSONResponse(content={
            "items": items,
            "count": len(items),
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Unified predictions endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions")
async def get_predictions(
    days_ahead: int = Query(7, ge=1, le=30),
    confidence_threshold: float = Query(0.5, ge=0.0, le=1.0)
):
    """Get predictions for upcoming matches"""
    try:
        predictions = predictor.predict_upcoming_matches(days_ahead)

        # Filter by confidence threshold
        filtered_predictions = [
            p for p in predictions
            if p['confidence_score'] >= confidence_threshold
        ]

        return {
            "predictions": filtered_predictions,
            "total": len(predictions),
            "filtered": len(filtered_predictions),
            "confidence_threshold": confidence_threshold,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error generating predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions/upcoming")
async def get_upcoming_predictions(
    days: int = Query(7, ge=1, le=30),
    confidence_threshold: float = Query(0.0, ge=0.0, le=1.0)
):
    """Static route to avoid collision with /predictions/{match_id}; returns upcoming match predictions."""
    try:
        predictions = predictor.predict_upcoming_matches(days)
        filtered_predictions = [
            p for p in predictions if p.get('confidence_score', 0.0) >= confidence_threshold
        ]
        return {
            "predictions": filtered_predictions,
            "total": len(predictions),
            "filtered": len(filtered_predictions),
            "confidence_threshold": confidence_threshold,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error generating upcoming predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions/{match_id}")
async def get_match_prediction(match_id: int):
    """Get prediction for a specific match"""
    try:
        conn = sqlite3.connect(DB_PATH)

        match_query = f'''
            SELECT m.*,
                   ht.{TEAM_NAME_COL} as home_team_name,
                   at.{TEAM_NAME_COL} as away_team_name,
                   m.{MATCH_DATE_COL} AS match_date
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE m.{MATCH_ID_COL} = ?
        '''

        match_df = pd.read_sql_query(match_query, conn, params=[match_id])
        conn.close()

        if match_df.empty:
            raise HTTPException(status_code=404, detail="Match not found")

        match = match_df.iloc[0]

        # Generate prediction
        prediction = predictor.predict(match['home_team_name'], match['away_team_name'])
        prediction['match_info'] = {
            'match_id': match_id,
            'date': match['match_date'],  # backward-compatible key using normalized match_date
            'home_team_name': match['home_team_name'],
            'away_team_name': match['away_team_name'],
            'league': match['league']
        }

        return prediction

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating match prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/teams/{team_id}")
async def get_team_metrics(
    team_id: int,
    window_days: int = Query(30, ge=7, le=365)
):
    """Get detailed metrics for a specific team"""
    try:
        metrics_data = metrics.compute_rolling_metrics(team_id, window_days)

        if not metrics_data:
            raise HTTPException(status_code=404, detail="Team not found or insufficient data")

        return {
            "team_id": team_id,
            "window_days": window_days,
            "metrics": metrics_data,
            "timestamp": datetime.now().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing team metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/standings/{league}")
async def get_league_standings(league: str, season: Optional[str] = None):
    """Get league standings with detailed statistics"""
    try:
        # Handle optional season with default value
        effective_season = season if season is not None else "current"
        standings = metrics.compute_league_standings(league, effective_season)

        if standings.empty:
            return {
                "league": league,
                "season": season,
                "standings": [],
                "message": "No data available for this league/season"
            }

        return {
            "league": league,
            "season": season,
            "standings": standings.to_dict('records'),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error computing league standings: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/headtohead/{team1_id}/{team2_id}")
async def get_head_to_head(team1_id: int, team2_id: int):
    """Get head-to-head statistics between two teams"""
    try:
        h2h_stats = metrics.compute_head_to_head(team1_id, team2_id)

        return {
            "team1_id": team1_id,
            "team2_id": team2_id,
            "statistics": h2h_stats,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error computing head-to-head: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports")
async def get_reports():
    """Get available reports"""
    try:
        reports_dir = Path("D:/FootballAIPro/reports")

        if not reports_dir.exists():
            return {"reports": [], "message": "No reports directory found"}

        available_reports = []

        for date_dir in reports_dir.iterdir():
            if date_dir.is_dir():
                date_reports = {
                    "date": date_dir.name,
                    "files": []
                }

                for report_file in date_dir.glob("*.json"):
                    date_reports["files"].append({
                        "name": report_file.name,
                        "size": report_file.stat().st_size,
                        "modified": datetime.fromtimestamp(report_file.stat().st_mtime).isoformat()
                    })

                if date_reports["files"]:
                    available_reports.append(date_reports)

        # Sort by date (newest first)
        available_reports.sort(key=lambda x: x["date"], reverse=True)

        return {
            "reports": available_reports,
            "total_dates": len(available_reports),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error fetching reports: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports/{date}/{filename}")
async def get_report_file(date: str, filename: str):
    """Download a specific report file"""
    try:
        report_file = Path(f"D:/FootballAIPro/reports/{date}/{filename}")

        if not report_file.exists():
            raise HTTPException(status_code=404, detail="Report not found")

        return FileResponse(
            path=report_file,
            filename=filename,
            media_type="application/json"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving report file: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dashboard")
async def get_dashboard_data():
    """Get comprehensive dashboard data"""
    try:
        conn = sqlite3.connect(DB_PATH)

        # Basic statistics
        team_count = pd.read_sql_query("SELECT COUNT(*) as count FROM teams", conn).iloc[0]['count']
        match_count = pd.read_sql_query("SELECT COUNT(*) as count FROM matches", conn).iloc[0]['count']

        # Recent matches
        recent_matches = pd.read_sql_query(f'''
            SELECT m.*,
                   ht.{TEAM_NAME_COL} as home_team_name,
                   at.{TEAM_NAME_COL} as away_team_name,
                   m.{MATCH_DATE_COL} AS match_date
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE m.{MATCH_DATE_COL} >= date('now', '-7 days')
            ORDER BY m.{MATCH_DATE_COL} DESC
            LIMIT 10
        ''', conn)

        # Upcoming matches (be robust to legacy schemas without a 'status' column)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(matches)")
        match_cols = [row[1] for row in cur.fetchall()]
        status_filter = "AND m.status = 'scheduled'" if 'status' in match_cols else ""

        upcoming_sql = f'''
            SELECT m.*,
                   ht.{TEAM_NAME_COL} as home_team_name,
                   at.{TEAM_NAME_COL} as away_team_name,
                   m.{MATCH_DATE_COL} AS match_date
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.{TEAM_ID_COL}
            JOIN teams at ON m.away_team_id = at.{TEAM_ID_COL}
            WHERE m.{MATCH_DATE_COL} >= date('now')
              {status_filter}
            ORDER BY m.{MATCH_DATE_COL} ASC
            LIMIT 10
        '''
        upcoming_matches = pd.read_sql_query(upcoming_sql, conn)

        conn.close()

        # Generate predictions for upcoming matches using predictor.predict_match_outcome
        upcoming_predictions = []
        if not upcoming_matches.empty:
            for _, match in upcoming_matches.iterrows():
                try:
                    prediction = predictor.predict_match_outcome(int(match['home_team_id']), int(match['away_team_id']))
                    prediction['match_info'] = {
                        'home_team_name': match['home_team_name'],
                        'away_team_name': match['away_team_name'],
                        'date': match['match_date']
                    }
                    upcoming_predictions.append(prediction)
                except Exception as e:
                    logger.error(f"Error predicting match {match.get('match_id', match.get('id'))}: {e}")
                    continue

        # Check for latest reports
        reports_dir = Path("D:/FootballAIPro/reports")
        latest_reports = {}

        if reports_dir.exists():
            report_dirs = [d for d in reports_dir.iterdir() if d.is_dir()]
            if report_dirs:
                latest_date = max(report_dirs).name
                latest_date_dir = reports_dir / latest_date

                for report_file in latest_date_dir.glob("*.json"):
                    report_type = report_file.stem.replace('_report', '')
                    try:
                        with open(report_file, 'r') as f:
                            latest_reports[report_type] = json.load(f)
                    except Exception as e:
                        logger.error(f"Error loading report {report_file}: {e}")
                        continue

        return {
            "dashboard": {
                "statistics": {
                    "total_teams": int(team_count),
                    "total_matches": int(match_count),
                    "recent_matches": recent_matches.to_dict('records') if not recent_matches.empty else [],
                    "upcoming_matches": upcoming_matches.to_dict('records') if not upcoming_matches.empty else [],
                    "upcoming_predictions": upcoming_predictions
                },
                "latest_reports": latest_reports,
                "system_status": {
                    "api_status": "running",
                    "database_status": "connected",
                    "last_update": datetime.now().isoformat()
                }
            },
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error generating dashboard data: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/refresh")
async def refresh_data(background_tasks: BackgroundTasks):
    """Trigger data refresh (runs in background)"""
    try:
        background_tasks.add_task(_run_data_refresh)

        return {
            "message": "Data refresh initiated",
            "status": "running_in_background",
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error initiating data refresh: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _run_data_refresh():
    """Run data refresh in background"""
    try:
        logger.info("Starting background data refresh")

        # Run ETL
        etl.run_etl()

        # Generate metrics report
        metrics.generate_metrics_report()

        # Generate predictions report
        predictor.generate_predictions_report()

        logger.info("Background data refresh completed")

    except Exception as e:
        logger.error(f"Background data refresh failed: {e}")

# Daily Retraining Endpoints


@app.get("/health/retraining")
async def get_retraining_health():
    """Get daily retraining system health status"""
    try:
        rt = get_retrainer()
        if rt is None:
            return {
                "status": "unhealthy",
                "error": "DailyRetrainer unavailable",
                "timestamp": datetime.now().isoformat()
            }
        status = rt.get_retraining_status()

        return {
            "status": "healthy" if status['system_status'] == 'ready' else "unhealthy",
            "retraining_status": status,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error checking retraining health: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


@app.post("/predictions/retrain")
async def trigger_manual_retraining(
    background_tasks: BackgroundTasks,
    reason: Optional[str] = Query(None, description="Reason for manual retraining")
):
    """Trigger manual model retraining"""
    try:
        background_tasks.add_task(_run_manual_retraining, reason)

        return {
            "message": "Manual retraining initiated",
            "status": "running_in_background",
            "reason": reason,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error initiating manual retraining: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions/retraining/status")
async def get_retraining_status():
    """Get current retraining status and recent results"""
    try:
        rt = get_retrainer()
        if rt is None:
            raise HTTPException(status_code=503, detail="DailyRetrainer unavailable")
        status = rt.get_retraining_status()

        # Check for recent retraining logs
        logs_dir = Path("D:/FootballAIPro/logs")
        recent_logs = []

        if logs_dir.exists():
            # Find recent daily retraining log files
            log_files = list(logs_dir.glob("daily_retraining_*.log"))
            log_files.sort(reverse=True)

            # Get the most recent log file
            if log_files:
                latest_log = log_files[0]
                try:
                    with open(latest_log, 'r') as f:
                        # Get last 50 lines of the log
                        lines = f.readlines()
                        recent_logs = lines[-50:] if len(lines) > 50 else lines
                except Exception as e:
                    logger.warning(f"Could not read log file: {e}")

        return {
            "status": status,
            "recent_logs": recent_logs,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error getting retraining status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions/retraining/history")
async def get_retraining_history(limit: int = Query(10, ge=1, le=100)):
    """Get retraining history and results"""
    try:
        logs_dir = Path("D:/FootballAIPro/logs/retraining")
        history = []

        if logs_dir.exists():
            # Find all retraining result files
            result_files = list(logs_dir.glob("daily_retraining_*.json"))
            result_files.sort(reverse=True)

            # Load recent results
            for result_file in result_files[:limit]:
                try:
                    with open(result_file, 'r') as f:
                        result = json.load(f)
                        history.append({
                            "file": result_file.name,
                            "start_time": result.get('start_time'),
                            "status": result.get('status'),
                            "duration_minutes": result.get('duration_minutes'),
                            "retrain_metrics": result.get('retrain_metrics', {}),
                            "validation_metrics": result.get('validation_metrics', {})
                        })
                except Exception as e:
                    logger.warning(f"Could not load result file {result_file}: {e}")
                    continue

        return {
            "history": history,
            "total_entries": len(history),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error getting retraining history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _run_manual_retraining(reason: Optional[str] = None):
    """Run manual retraining in background"""
    try:
        logger.info(f"Starting manual retraining (reason: {reason})")

        import asyncio

        async def run_retraining():
            rt = get_retrainer()
            if rt is None:
                logger.warning("Manual retraining requested but DailyRetrainer is unavailable")
                return
            results = await rt.run_daily_retraining()

            # Save results with manual trigger indicator
            results['trigger_type'] = 'manual'
            results['trigger_reason'] = reason

            log_dir = Path("D:/FootballAIPro/logs")
            log_dir.mkdir(parents=True, exist_ok=True)

            results_file = log_dir / f"manual_retraining_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)

            logger.info(f"Manual retraining completed: {results['status']}")

        # Run the async function
        asyncio.run(run_retraining())

    except Exception as e:
        logger.error(f"Manual retraining failed: {e}")

# -----------------------
# Admin prompt (Omnicore/Ollama) and Aggregated Predictions endpoints
# -----------------------

# Attempt to load Omnicore agent and Ollama fallback


_ADMIN_AGENT_AVAILABLE = False
_ai_agent = None
try:
    from .omnicore_ai_agent import ai_agent as _ai_agent
    _ADMIN_AGENT_AVAILABLE = _ai_agent is not None
    logger.info("OmnicoreAIAgent loaded for admin prompt endpoint")
except Exception as e:
    logger.warning(f"OmnicoreAIAgent not available, will use Ollama fallback if possible: {e}")
    _ADMIN_AGENT_AVAILABLE = False

try:
    from .ollama_ai import OllamaAI
    _ollama_available = True
except Exception as e:
    logger.warning(f"OllamaAI import failed: {e}")
    _ollama_available = False

try:
    # Attempt to import ModelGateway for Consensus Verification
    # Assumes brains_engines is reachable
    sys.path.append(str(_project_root)) # Ensure root is in path
    from brains_engines.model_gateway import gateway as _model_gateway
    _model_gateway_available = True
except Exception as e:
    logger.warning(f"ModelGateway import failed: {e}")
    _model_gateway_available = False


async def _process_admin_prompt(text_in: str) -> Dict[str, Any]:
    """Core logic for handling admin prompt via Omnicore then Consensus Engine (ModelGateway)."""
    # Try Omnicore agent first (Internal specialized agents)
    if _ADMIN_AGENT_AVAILABLE and _ai_agent:
        try:
            # Omnicore process is synchronous
            result = _ai_agent.process(text_in)
            if isinstance(result, dict):
                text = result.get("output") or result.get("response") or json.dumps(result)
            else:
                text = str(result)
            return {
                "response": text,
                "source": "omnicore",
                "timestamp": datetime.now().isoformat()
            }
        except RuntimeError:
            # Expected if no handler matches (e.g. general knowledge question)
            pass
        except Exception as e:
            logger.warning(f"Omnicore agent failed, attempting Consensus fallback: {e}")

    # Fallback to Consensus Engine via ModelGateway
    if _model_gateway_available:
        try:
            # Enforce parallel verification as per OmniCore Directive
            verification = await _model_gateway.verify_fact(text_in)
            
            # Format the output based on consensus results
            conclusion = verification.get("conclusion", "")
            confidence = verification.get("confidence", 0.0)
            status = verification.get("status", "UNVERIFIED")
            sources = verification.get("sources", [])
            
            # Construct display text
            header = f"**{status}** (Confidence: {confidence:.2f})\n\n"
            body = conclusion
            
            # Append sources
            source_list = []
            for s in sources:
                provider = s.get("provider", "unknown")
                model = s.get("model", "unknown")
                source_list.append(f"- {provider} ({model})")
            
            sources_text = "\n\n**Sources:**\n" + "\n".join(source_list) if source_list else ""
            
            full_response = header + body + sources_text
            
            return {
                "response": full_response,
                "source": "consensus_engine",
                "verification_data": verification,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Consensus Engine failed: {e}")

    # Fallback to legacy Ollama if ModelGateway fails or is unavailable
    if _ollama_available:
        try:
            ollama = OllamaAI()
            # Use the low-level request to get raw model output
            text = ollama._make_request(text_in)
            return {
                "response": text,
                "source": "ollama",
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Ollama fallback failed: {e}")

    # Final fallback
    return {
        "response": "No AI service available to process the prompt right now.",
        "source": "none",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/admin/prompt")
async def admin_prompt(
    query: Optional[str] = Query(None, min_length=3, description="Admin prompt text (query string)"),
    prompt: Optional[str] = Body(None, embed=True, description="Admin prompt text (JSON body: { 'prompt': '...' })")
):
    """Process an admin prompt using Omnicore-first, with Ollama fallback.
    Returns a JSON with 'response' and 'source' indicating which service handled it.
    """
    text_in = (query or prompt or "").strip()
    if not text_in or len(text_in) < 3:
        raise HTTPException(status_code=422, detail="Provide 'query' as a URL parameter or 'prompt' in JSON body with minimum length 3")
    return await _process_admin_prompt(text_in)


@app.get("/api/admin/prompt")
async def admin_prompt_get(
    query: str = Query(..., min_length=3, description="Admin prompt text (query string)")
):
    """GET variant for environments that prefer query string only without a POST body."""
    return await _process_admin_prompt(query.strip())

# -----------------------
# Unified AI orchestration aliases
# -----------------------


@app.post("/ai/prompt")
async def ai_prompt(
    query: Optional[str] = Query(None, min_length=3, description="AI prompt text (query string)"),
    prompt: Optional[str] = Body(None, embed=True, description="AI prompt text (JSON body: { 'prompt': '...' })")
):
    text_in = (query or prompt or "").strip()
    if not text_in or len(text_in) < 3:
        raise HTTPException(status_code=422, detail="Provide 'query' as a URL parameter or 'prompt' in JSON body with minimum length 3")
    return await _process_admin_prompt(text_in)


@app.get("/ai/prompt")
async def ai_prompt_get(
    query: str = Query(..., min_length=3, description="AI prompt text (query string)")
):
    return await _process_admin_prompt(query.strip())


@app.post("/ai/action")
async def ai_action(
    action: str = Body(..., embed=True, description="Action name, e.g., retrain_predictions|rebuild_indexes|refresh_data"),
    params: Dict[str, Any] = Body({}, embed=True, description="Action parameters"),
    dry_run: bool = Body(True, embed=True, description="If true, simulate without executing"),
    auto_resolve: bool = Body(False, embed=True, description="If true, perform safe operations automatically"),
    approval_token: Optional[str] = Body(None, embed=True, description="Optional approval token for non-dry-run operations")
):
    # Delegate to the admin action handler
    return await admin_action(action=action, params=params, dry_run=dry_run, auto_resolve=auto_resolve, approval_token=approval_token)


@app.get("/ai/status")
async def ai_status(limit: int = Query(3, ge=1, le=50)):
    """Return a quick status summary including API readiness and recent admin actions."""
    status: Dict[str, Any] = {}
    try:
        ready = await readyz()
        status["api_ready"] = (ready == "ok")
    except Exception as e:
        status["api_ready"] = False
        status["error"] = str(e)

    # Last N admin actions
    log_file = _ensure_logs_dir() / "admin_actions.jsonl"
    logs: List[Dict[str, Any]] = []
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                for line in f.readlines()[-limit:]:
                    try:
                        logs.append(json.loads(line))
                    except Exception:
                        continue
        except Exception as e:
            status["logs_error"] = str(e)

    status["recent_admin_actions"] = logs[::-1]
    status["count"] = len(logs)
    status["timestamp"] = datetime.now().isoformat()
    return status

# -----------------------
# Admin actions with audit logging
# -----------------------


def _ensure_logs_dir() -> Path:
    log_dir = Path("D:/FootballAIPro/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _write_audit_log(record: Dict[str, Any]) -> Path:
    log_dir = _ensure_logs_dir()
    log_file = log_dir / "admin_actions.jsonl"
    # Add common fields
    record.setdefault("id", str(uuid.uuid4()))
    record.setdefault("timestamp", datetime.now().isoformat())
    # Append as JSON Lines
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return log_file


@app.post("/api/admin/action")
async def admin_action(
    action: str = Body(..., embed=True, description="Action name, e.g., retrain_predictions|rebuild_indexes|refresh_data"),
    params: Dict[str, Any] = Body({}, embed=True, description="Action parameters"),
    dry_run: bool = Body(True, embed=True, description="If true, simulate without executing"),
    auto_resolve: bool = Body(False, embed=True, description="If true, perform safe operations automatically"),
    approval_token: Optional[str] = Body(None, embed=True, description="Optional approval token for non-dry-run operations")
):
    """Perform an admin action with optional dry-run and audit logging.
    Returns an audit record including status and any result summary.
    """
    record = {
        "action": action,
        "params": params,
        "dry_run": dry_run,
        "auto_resolve": auto_resolve,
    }

    try:
        # Map of supported actions
        # Note: Heavy operations run via BackgroundTasks or async functions to avoid blocking
        result_summary: Dict[str, Any] = {}

        if dry_run:
            result_summary = {"message": f"Dry-run: would execute '{action}' with params", "params": params}
            record["status"] = "dry_run"
            record["result"] = result_summary
            _write_audit_log(record)
            return record

        # Non-dry-run requires minimal approval_token (can be customized later)
        if not approval_token:
            record["status"] = "rejected"
            record["result"] = {"error": "approval_token required for non-dry-run actions"}
            _write_audit_log(record)
            raise HTTPException(status_code=403, detail="approval_token required for non-dry-run actions")

        if action == "retrain_predictions":
            # Trigger manual retraining via existing DailyRetrainer (lazy init)
            try:
                rt = get_retrainer()
                if rt is None:
                    record["status"] = "error"
                    record["result"] = {"error": "DailyRetrainer unavailable"}
                else:
                    # run async retraining within this handler
                    status = await rt.run_daily_retraining()
                    result_summary = {"message": "Retraining completed", "status": status}
                    record["status"] = "executed"
                    record["result"] = result_summary
            except Exception as e:
                record["status"] = "error"
                record["result"] = {"error": str(e)}

        elif action == "rebuild_indexes":
            # Rebuild common indexes for performance
            try:
                with sqlite3.connect(DB_PATH) as conn:
                    cur = conn.cursor()
                    cur.execute("PRAGMA table_info(matches)")
                    match_cols = [row[1] for row in cur.fetchall()]
                    if "match_date" in match_cols:
                        cur.execute("CREATE INDEX IF NOT EXISTS idx_matches_match_date ON matches(match_date)")
                    elif "date" in match_cols:
                        cur.execute("CREATE INDEX IF NOT EXISTS idx_matches_date ON matches(date)")
                    cur.execute("CREATE INDEX IF NOT EXISTS idx_matches_home ON matches(home_team_id)")
                    cur.execute("CREATE INDEX IF NOT EXISTS idx_matches_away ON matches(away_team_id)")
                    conn.commit()
                result_summary = {"message": "Indexes rebuilt"}
                record["status"] = "executed"
                record["result"] = result_summary
            except Exception as e:
                record["status"] = "error"
                record["result"] = {"error": str(e)}

        elif action == "refresh_data":
            # Run ETL pipeline to refresh data
            try:
                etl_runner = FootballETL(DB_PATH)
                etl_status = etl_runner.run_etl()
                result_summary = {"message": "ETL pipeline executed", "status": etl_status}
                record["status"] = "executed"
                record["result"] = result_summary
            except Exception as e:
                record["status"] = "error"
                record["result"] = {"error": str(e)}

        else:
            record["status"] = "unknown_action"
            record["result"] = {"error": f"Unsupported action '{action}'"}

    finally:
        _write_audit_log(record)

    return record


@app.get("/api/admin/action/logs")
async def admin_action_logs(limit: int = Query(50, ge=1, le=1000)):
    """Return the most recent admin action audit logs."""
    log_file = _ensure_logs_dir() / "admin_actions.jsonl"
    if not log_file.exists():
        return {"logs": [], "count": 0, "timestamp": datetime.now().isoformat()}
    try:
        lines = []
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f.readlines()[-limit:]:
                try:
                    lines.append(json.loads(line))
                except Exception:
                    continue
        return {"logs": lines[::-1], "count": len(lines), "timestamp": datetime.now().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health/views")
async def health_views(limit: int = Query(3, ge=1, le=10)):
    """Aggregate health of key database views with fallback to base tables, and recent pipeline/admin activity.
    Returns a structure consumed by the dashboard UI.
    """
    def _count_table(conn: sqlite3.Connection, name: str) -> Optional[int]:
        try:
            cur = conn.cursor()
            cur.execute(f"SELECT COUNT(*) FROM {name}")
            row = cur.fetchone()
            return int(row[0]) if row and row[0] is not None else 0
        except Exception:
            return None

    views: Dict[str, Dict[str, Any]] = {}
    extras: Dict[str, Any] = {}
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()

            def _exists_view(vname: str) -> bool:
                try:
                    q = "SELECT name FROM sqlite_master WHERE type='view' AND name=?"
                    return cur.execute(q, (vname,)).fetchone() is not None
                except Exception:
                    return False

            # Teams
            tv_exists = _exists_view("teams_v")
            tv_count = _count_table(conn, "teams_v") if tv_exists else _count_table(conn, "teams")
            views["teams_v"] = {
                "exists": tv_exists,
                "count": tv_count if tv_count is not None else 0,
                "select_ok": tv_count is not None,
                "fallback_used": not tv_exists
            }

            # Matches
            mv_exists = _exists_view("matches_v")
            mv_count = _count_table(conn, "matches_v") if mv_exists else _count_table(conn, "matches")
            views["matches_v"] = {
                "exists": mv_exists,
                "count": mv_count if mv_count is not None else 0,
                "select_ok": mv_count is not None,
                "fallback_used": not mv_exists
            }

            # Predictions
            pv_exists = _exists_view("predictions_v")
            pv_count = _count_table(conn, "predictions_v") if pv_exists else _count_table(conn, "predictions")
            views["predictions_v"] = {
                "exists": pv_exists,
                "count": pv_count if pv_count is not None else 0,
                "select_ok": pv_count is not None,
                "fallback_used": not pv_exists
            }

            # Additional quick checks (optional)
            try:
                cur.execute("SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table','view')")
                extras["objects_count"] = int(cur.fetchone()[0])
            except Exception:
                pass
    except Exception as e:
        # If DB fails entirely, mark all as unavailable
        views = {
            "teams_v": {"exists": False, "count": 0, "select_ok": False, "error": str(e)},
            "matches_v": {"exists": False, "count": 0, "select_ok": False, "error": str(e)},
            "predictions_v": {"exists": False, "count": 0, "select_ok": False, "error": str(e)}
        }

    # Recent admin actions
    try:
        admin_file = _ensure_logs_dir() / "admin_actions.jsonl"
        if admin_file.exists():
            with open(admin_file, "r", encoding="utf-8") as f:
                lines = f.readlines()[-50:]
                extras["admin_actions_recent"] = [json.loads(line) for line in lines if line.strip()]
                extras["admin_actions_count"] = len(extras["admin_actions_recent"])
    except Exception:
        extras["admin_actions_recent"] = []
        extras["admin_actions_count"] = 0

    # Recent pipeline runs
    try:
        pipeline_file = Path("D:/FootballAIPro/logs/pipeline_runs.jsonl")
        if pipeline_file.exists():
            with open(pipeline_file, "r", encoding="utf-8") as f:
                lines = f.readlines()[-50:]
                recent = []
                for line in lines:
                    try:
                        recent.append(json.loads(line))
                    except Exception:
                        continue
                extras["pipeline_runs_recent"] = recent
                extras["pipeline_runs_count"] = len(recent)
                extras["latest_pipeline_run"] = recent[-1] if recent else None
    except Exception:
        extras["pipeline_runs_recent"] = []
        extras["pipeline_runs_count"] = 0
        extras["latest_pipeline_run"] = None

    return {
        "views": views,
        "extras": extras,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/dashboard/predictions/aggregated")
async def get_aggregated_predictions(days: int = Query(30, ge=1, le=90)):
    """Aggregate upcoming predictions into daily/weekly/monthly summaries using the
    resilient prediction pipeline. Returns counts and average confidence by period.
    """
    try:
        # Use the robust upcoming predictions generator (schema-aware)
        preds = predictor.predict_upcoming_matches(days)
        if not preds:
            return {"daily": [], "weekly": [], "monthly": [], "count": 0, "timestamp": datetime.now().isoformat()}

        # Normalize records for aggregation
        upcoming_predictions = []
        for p in preds:
            try:
                date_str = p.get('match_info', {}).get('date')
                conf = p.get('confidence_score')
                upcoming_predictions.append({
                    "date": date_str,
                    "confidence": float(conf) if conf is not None else None
                })
            except Exception:
                continue

        # Helper to aggregate by period
        def aggregate(preds, key_func):
            groups = {}
            for p in preds:
                try:
                    d = pd.to_datetime(p['date']).to_pydatetime()
                except Exception:
                    continue
                k = key_func(d)
                g = groups.setdefault(k, {"count": 0, "avg_confidence": 0.0})
                g["count"] += 1
                if p.get("confidence") is not None:
                    g["avg_confidence"] += float(p["confidence"])
            # finalize averages
            out = []
            for k, v in groups.items():
                avg = (v["avg_confidence"] / v["count"]) if v["count"] > 0 else None
                out.append({"period": k, "count": v["count"], "avg_confidence": round(avg, 3) if avg is not None else None})
            # sort by period
            try:
                out.sort(key=lambda x: x["period"])
            except Exception:
                pass
            return out

        daily = aggregate(upcoming_predictions, key_func=lambda d: d.strftime("%Y-%m-%d"))
        weekly = aggregate(upcoming_predictions, key_func=lambda d: f"{d.isocalendar().year}-W{d.isocalendar().week:02d}")
        monthly = aggregate(upcoming_predictions, key_func=lambda d: d.strftime("%Y-%m"))

        return {
            "daily": daily,
            "weekly": weekly,
            "monthly": monthly,
            "count": len(upcoming_predictions),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Aggregated predictions error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------
# Dashboard predictions summary
# -----------------------


@app.get("/api/dashboard/predictions/summary")
async def get_dashboard_predictions_summary(
    days_ahead: int = Query(7, ge=1, le=90),
    confidence_threshold: float = Query(0.0, ge=0.0, le=1.0),
    show_all: bool = Query(False),
    days_back: int = Query(30, ge=1, le=365),
    source: str = Query("all", regex="^(all|internal|external|database|json)$")
):
    """Return summary and upcoming predictions for dashboard consumption.
    Supports multiple sources and basic filtering parameters referenced by the UI/tests.
    """
    try:
        def normalize_item(p: Dict[str, Any], src_label: str) -> Optional[Dict[str, Any]]:
            try:
                mi = p.get("match_info", {})
                probs = p.get("outcome_probabilities", {})
                # Support new daily schema fields
                teams = p.get("teams", {})
                preds_new = p.get("predictions", {})
                wdl = preds_new.get("wdl", {}) if isinstance(preds_new, dict) else {}
                item: Dict[str, Any] = {
                    "home_team": mi.get("home_team_name") or teams.get("home") or p.get("home_team") or p.get("home") or mi.get("home"),
                    "away_team": mi.get("away_team_name") or teams.get("away") or p.get("away_team") or p.get("away") or mi.get("away"),
                    "home_win_prob": float(wdl.get("home")) if wdl.get("home") is not None else (
                        float(probs.get("home_win")) if probs.get("home_win") is not None else float(p.get("home_win_prob", 0.0))
                    ),
                    "draw_prob": float(wdl.get("draw")) if wdl.get("draw") is not None else (
                        float(probs.get("draw")) if probs.get("draw") is not None else float(p.get("draw_prob", 0.0))
                    ),
                    "away_win_prob": float(wdl.get("away")) if wdl.get("away") is not None else (
                        float(probs.get("away_win")) if probs.get("away_win") is not None else float(p.get("away_win_prob", 0.0))
                    ),
                }
                mid = mi.get("match_id") or p.get("match_id")
                if mid is not None:
                    try:
                        item["match_id"] = int(mid)
                    except Exception:
                        item["match_id"] = mid
                item["source"] = src_label
                # Add rich fields for dashboard rendering
                item["kickoff_utc"] = p.get("kickoff_utc") or mi.get("date") or p.get("date")
                item["league"] = p.get("league") or mi.get("league")
                item["competition"] = p.get("competition") or mi.get("competition")
                metrics = p.get("metrics") or {}
                if isinstance(metrics, dict):
                    item["metrics"] = {
                        "scores": metrics.get("scores"),
                        "assists": metrics.get("assists"),
                        "fouls": metrics.get("fouls"),
                        "cards": metrics.get("cards")
                    }
                citations = p.get("citations") or p.get("verification", {}).get("citations")
                if citations and isinstance(citations, list):
                    # ensure minimal structure
                    item["citations"] = [
                        {
                            "source": c.get("source") or c.get("name") or c.get("site"),
                            "url": c.get("url") or c.get("link"),
                            "verified_at": c.get("verified_at") or c.get("timestamp")
                        } for c in citations if isinstance(c, dict)
                    ]
                else:
                    item["citations"] = []
                # Conflicts panel support
                conflicts = []
                ver_fields = p.get("verification", {}).get("fields")
                if isinstance(ver_fields, list):
                    for vf in ver_fields:
                        try:
                            if vf.get("conflicts"):
                                conflicts.append({
                                    "field": vf.get("field_name") or vf.get("field"),
                                    "consensus": vf.get("consensus_value"),
                                    "sources": vf.get("sources") or [],
                                    "notes": vf.get("notes") or ''
                                })
                        except Exception:
                            continue
                audit = p.get("audit") or {}
                if isinstance(audit.get("discrepancies"), list):
                    for d in audit.get("discrepancies"):
                        if isinstance(d, dict):
                            conflicts.append(d)
                item["conflicts"] = conflicts
                conf = p.get("confidence_score") or p.get("confidence") or p.get("confidenceLevel")
                if conf is not None and not show_all:
                    try:
                        if float(conf) < confidence_threshold:
                            return None
                    except Exception:
                        pass
                return item
            except Exception:
                return None

        def load_internal() -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            try:
                preds = predictor.predict_upcoming_matches(days_ahead)
                for p in preds:
                    it = normalize_item(p, "internal")
                    if it:
                        items.append(it)
            except Exception as e:
                logger.warning(f"Internal predictions failed: {e}")
            return items

        def load_json() -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            try:
                candidates = [
                    Path("D:/data/daily_predictions.jsonl"),
                    Path("D\\data\\daily_predictions.jsonl"),
                    Path("outputs/dashboard/predictions_daily.jsonl")
                ]
                daily_path = next((p for p in candidates if p.exists()), None)
                if daily_path:
                    with open(daily_path, "r", encoding="utf-8") as f:
                        # Read last 300 lines to cover today fixtures
                        lines = f.readlines()[-300:]
                        for line in lines:
                            try:
                                rec = json.loads(line)
                                it = normalize_item(rec, "json")
                                if it:
                                    items.append(it)
                            except Exception:
                                continue
            except Exception as e:
                logger.warning(f"JSON source load failed: {e}")
            return items

        def load_database() -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            try:
                with sqlite3.connect(DB_PATH) as conn:
                    cur = conn.cursor()
                    has_external = cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='external_predictions'"
                    ).fetchone()
                    table = "predictions"
                    if has_external:
                        table = "external_predictions"
                    q = f"""
                        SELECT p.home_team, p.away_team, p.home_win_prob, p.draw_prob, p.away_win_prob,
                               COALESCE(p.match_id, p.id) AS match_id
                        FROM {table} p
                        WHERE date(p.prediction_date) BETWEEN date('now') AND date('now', ?)
                        ORDER BY p.prediction_date ASC
                    """
                    df = pd.read_sql_query(q, conn, params=[f"+{days_ahead} days"])
                    for _, row in df.iterrows():
                        try:
                            items.append({
                                "home_team": row.get("home_team"),
                                "away_team": row.get("away_team"),
                                "home_win_prob": float(row.get("home_win_prob", 0.0) or 0.0),
                                "draw_prob": float(row.get("draw_prob", 0.0) or 0.0),
                                "away_win_prob": float(row.get("away_win_prob", 0.0) or 0.0),
                                "match_id": int(row.get("match_id")) if row.get("match_id") is not None else None,
                                "source": "database"
                            })
                        except Exception:
                            continue
            except Exception as e:
                logger.warning(f"Database source load failed: {e}")
            return items

        def load_external() -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            try:
                with sqlite3.connect(DB_PATH) as conn:
                    cur = conn.cursor()
                    has_external = cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='external_predictions'"
                    ).fetchone()
                    if not has_external:
                        return []
                    q = """
                        SELECT home_team, away_team, home_win_prob, draw_prob, away_win_prob, match_id
                        FROM external_predictions
                        WHERE date(prediction_date) BETWEEN date('now') AND date('now', ?)
                        ORDER BY prediction_date ASC
                    """
                    df = pd.read_sql_query(q, conn, params=[f"+{days_ahead} days"])
                    for _, row in df.iterrows():
                        try:
                            items.append({
                                "home_team": row.get("home_team"),
                                "away_team": row.get("away_team"),
                                "home_win_prob": float(row.get("home_win_prob", 0.0) or 0.0),
                                "draw_prob": float(row.get("draw_prob", 0.0) or 0.0),
                                "away_win_prob": float(row.get("away_win_prob", 0.0) or 0.0),
                                "match_id": int(row.get("match_id")) if row.get("match_id") is not None else None,
                                "source": "external"
                            })
                        except Exception:
                            continue
            except Exception as e:
                logger.warning(f"External source load failed: {e}")
            return items

        if source == "internal":
            upcoming = load_internal()
        elif source == "json":
            upcoming = load_json()
        elif source == "database":
            upcoming = load_database()
        elif source == "external":
            upcoming = load_external()
        else:
            combined: List[Dict[str, Any]] = []
            seen: set = set()
            for loader, label in [
                (load_internal, "internal"),
                (load_json, "json"),
                (load_external, "external"),
                (load_database, "database")
            ]:
                items = loader()
                for it in items:
                    key = it.get("match_id") or f"{it.get('home_team')}|{it.get('away_team')}|{label}"
                    if key in seen:
                        continue
                    seen.add(key)
                    combined.append(it)
            upcoming = combined

        conf_bins = {"0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
        try:
            preds_internal = predictor.predict_upcoming_matches(days_ahead)
            for p in preds_internal:
                c = float(p.get("confidence_score") or 0.0)
                if c < 0.2:
                    conf_bins["0-0.2"] += 1
                elif c < 0.4:
                    conf_bins["0.2-0.4"] += 1
                elif c < 0.6:
                    conf_bins["0.4-0.6"] += 1
                elif c < 0.8:
                    conf_bins["0.6-0.8"] += 1
                else:
                    conf_bins["0.8-1.0"] += 1
        except Exception:
            pass

        summary_stats = {
            "total_upcoming": len(upcoming),
            "avg_confidence": None,
            "high_confidence_count": None
        }
        try:
            confs = [float(p.get("confidence_score", 0.0) or 0.0) for p in predictor.predict_upcoming_matches(days_ahead)]
            if confs:
                summary_stats["avg_confidence"] = round(sum(confs) / len(confs), 3)
                summary_stats["high_confidence_count"] = len([c for c in confs if c >= max(0.6, confidence_threshold)])
        except Exception:
            pass

        return {
            "summary_stats": summary_stats,
            "upcoming_predictions": upcoming,
            "confidence_analysis": {"bins": conf_bins},
            "source_filter": source,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Predictions summary error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------
# Unified predictions (verified-only by default)
# -----------------------


@app.get("/api/predictions/unified")
async def get_unified_predictions(
    days_ahead: int = Query(14, ge=1, le=365),
    verified_only: bool = Query(True),
    min_citations: int = Query(2, ge=0, le=10),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    competition: Optional[str] = Query(None),
    team: Optional[str] = Query(None)
):
    """Return unified predictions strictly from the daily JSONL schema.
    Defaults to verified-only (>= min_citations), filters out unverified/fake items,
    and exposes a consistent shape for the frontend unified display.

    This endpoint intentionally avoids synthetic or fallback generation and focuses on
    real fixtures with verified citations.
    """
    try:
        candidates = [
            Path("D:/data/daily_predictions.jsonl"),
            Path("D\\data\\daily_predictions.jsonl"),
            Path("outputs/dashboard/predictions_daily.jsonl")
        ]
        daily_path = next((p for p in candidates if p.exists()), None)
        if not daily_path:
            return {
                "items": [],
                "count": 0,
                "message": "No daily predictions file found",
                "timestamp": datetime.now().isoformat()
            }

        # Read recent lines only to avoid heavy load
        try:
            with open(daily_path, "r", encoding="utf-8") as f:
                lines = f.readlines()[-1000:]
        except Exception:
            lines = []

        items: List[Dict[str, Any]] = []
        now = datetime.now().date()
        # Use standard datetime.timedelta to avoid mixing pandas Timedelta with Python date
        cutoff = now + timedelta(days=days_ahead)

        for line in lines:
            try:
                rec = json.loads(line)
            except Exception:
                continue

            mi = rec.get("match_info", {})
            teams = rec.get("teams", {})
            preds = rec.get("predictions") or {}
            wdl = preds.get("wdl") if isinstance(preds, dict) else None

            # Determine verification status
            citations = rec.get("citations") or []
            audit = rec.get("audit") or {}
            risk = (audit.get("risk") or "").lower()
            has_required_citations = isinstance(citations, list) and len(citations) >= min_citations
            verified_ok = has_required_citations and risk != "fail_closed_missing_citations"

            if verified_only and not verified_ok:
                continue

            # Date filter
            d_str = rec.get("kickoff_utc") or mi.get("date") or rec.get("date")
            if not d_str:
                continue
            try:
                d_val = pd.to_datetime(d_str).date()
            except Exception:
                continue
            if d_val < now or d_val > cutoff.date():
                continue

            # Competition/team filters
            league = rec.get("league") or mi.get("league") or ""
            comp = rec.get("competition") or mi.get("competition") or league or ""
            if competition:
                if str(competition).lower() not in str(comp).lower():
                    continue
            if team:
                t_match = (str(teams.get("home") or mi.get("home_team_name") or "").lower(),
                           str(teams.get("away") or mi.get("away_team_name") or "").lower())
                if (str(team).lower() not in t_match[0]) and (str(team).lower() not in t_match[1]):
                    continue

            # Probabilities mapping
            probs = rec.get("outcome_probabilities", {})

            def _float(x):
                try:
                    return float(x)
                except Exception:
                    return None

            home_prob = _float(wdl.get("home") if wdl else None) or _float(probs.get("home_win")) or _float(rec.get("home_win_prob")) or 0.0
            draw_prob = _float(wdl.get("draw") if wdl else None) or _float(probs.get("draw")) or _float(rec.get("draw_prob")) or 0.0
            away_prob = _float(wdl.get("away") if wdl else None) or _float(probs.get("away_win")) or _float(rec.get("away_win_prob")) or 0.0

            # Confidence threshold
            conf_obj = rec.get("confidence") or {}
            conf_cal = _float(conf_obj.get("calibrated")) or _float(rec.get("confidence_score")) or 0.0
            if conf_cal is not None and conf_cal < min_confidence:
                continue

            # BTTS/Over-Under mapping
            btts_val = preds.get("btts") if isinstance(preds, dict) else None
            if isinstance(btts_val, dict):
                btts_prob = _float(btts_val.get("prob_btts_yes")) or _float(btts_val.get("probability"))
            else:
                btts_prob = _float(btts_val)
            ou_15 = preds.get("over_1_5") if isinstance(preds, dict) else None
            ou_25 = preds.get("over_2_5") if isinstance(preds, dict) else None
            ou_15_prob = _float(ou_15.get("probability") if isinstance(ou_15, dict) else ou_15)
            ou_25_prob = _float(ou_25.get("probability") if isinstance(ou_25, dict) else ou_25)

            metrics_obj = rec.get("metrics") or {}
            venue_val = rec.get("venue") or mi.get("venue") or mi.get("stadium") or ""
            model_val = rec.get("model") or rec.get("model_version")

            item = {
                "match_id": rec.get("match_id") or mi.get("match_id"),
                "kickoff_utc": d_str,
                "league": league,
                "competition": comp,
                "home_team": teams.get("home") or mi.get("home_team_name"),
                "away_team": teams.get("away") or mi.get("away_team_name"),
                "venue": venue_val,
                "home_win_prob": home_prob,
                "draw_prob": draw_prob,
                "away_win_prob": away_prob,
                "btts_prob": btts_prob,
                "over_1_5_prob": ou_15_prob,
                "over_2_5_prob": ou_25_prob,
                "confidence": conf_cal,
                "model_version": model_val,
                "citations": [
                    {
                        "source": c.get("source"),
                        "url": c.get("url"),
                        "timestamp": c.get("timestamp") or c.get("verified_at")
                    } for c in citations if isinstance(c, dict)
                ],
                "citations_count": len(citations),
                "verified": verified_ok,
                "metrics": {
                    "scores": metrics_obj.get("scores"),
                    "assists": metrics_obj.get("assists"),
                    "fouls": metrics_obj.get("fouls"),
                    "cards": metrics_obj.get("cards")
                }
            }

            items.append(item)

        # Sort by kickoff date
        try:
            items.sort(key=lambda x: pd.to_datetime(x.get("kickoff_utc")).to_pydatetime())
        except Exception:
            pass

        return {
            "items": items,
            "count": len(items),
            "verified_only": verified_only,
            "timestamp": datetime.now().isoformat(),
            "source": "daily_jsonl"
        }
    except Exception as e:
        logger.error(f"Unified predictions error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------
# Unified predictions (range: last/next days)
# -----------------------


@app.get("/api/predictions/unified_range")
async def get_unified_predictions_range(
    days_back: int = Query(60, ge=0, le=365),
    days_ahead: int = Query(60, ge=0, le=365),
    verified_only: bool = Query(True),
    min_citations: int = Query(2, ge=0, le=10),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    competition: Optional[str] = Query(None),
    team: Optional[str] = Query(None)
):
    """Return unified predictions from the daily JSONL schema within a symmetric range.
    Includes fixtures from [today - days_back, today + days_ahead]. Defaults to verified-only
    items with at least `min_citations` and filters by optional competition/team.

    This complements /api/predictions/unified (which is forward-looking only) to support
    "Last N", "Next N", and "+/- N" UI ranges in the dashboard.
    """
    try:
        candidates = [
            Path("D:/data/daily_predictions.jsonl"),
            Path("D\\data\\daily_predictions.jsonl"),
            Path("outputs/dashboard/predictions_daily.jsonl")
        ]
        daily_path = next((p for p in candidates if p.exists()), None)
        if not daily_path:
            return {
                "items": [],
                "count": 0,
                "message": "No daily predictions file found",
                "timestamp": datetime.now().isoformat()
            }

        # Read a larger tail to cover broader ranges without loading entire file
        try:
            with open(daily_path, "r", encoding="utf-8") as f:
                lines = f.readlines()[-4000:]
        except Exception:
            lines = []

        items: List[Dict[str, Any]] = []
        today = datetime.now().date()
        start_date = today - timedelta(days=days_back)
        end_date = today + timedelta(days=days_ahead)

        comp_filter = (competition or "").strip().lower()
        team_filter = (team or "").strip().lower()

        def _float(x):
            try:
                return float(x)
            except Exception:
                return None

        for line in lines:
            try:
                rec = json.loads(line)
            except Exception:
                continue

            mi = rec.get("match_info", {})
            teams = rec.get("teams", {})
            preds = rec.get("predictions") or {}
            wdl = preds.get("wdl") if isinstance(preds, dict) else None

            citations = rec.get("citations") or []
            audit = rec.get("audit") or {}
            risk = (audit.get("risk") or "").lower()
            has_required_citations = isinstance(citations, list) and len(citations) >= min_citations
            verified_ok = has_required_citations and risk != "fail_closed_missing_citations"
            if verified_only and not verified_ok:
                continue

            # Date filter within symmetric range
            d_str = rec.get("kickoff_utc") or mi.get("date") or rec.get("date")
            if not d_str:
                continue
            try:
                d_val = pd.to_datetime(d_str).date()
            except Exception:
                continue
            if d_val < start_date.date() or d_val > end_date.date():
                continue

            # Competition/team filters
            league = rec.get("league") or mi.get("league") or ""
            comp = rec.get("competition") or mi.get("competition") or league or ""
            if comp_filter and comp_filter not in str(comp).lower():
                continue
            if team_filter:
                t_home = str(teams.get("home") or mi.get("home_team_name") or "").lower()
                t_away = str(teams.get("away") or mi.get("away_team_name") or "").lower()
                if team_filter not in t_home and team_filter not in t_away:
                    continue

            # Probabilities mapping
            probs = rec.get("outcome_probabilities", {})
            home_prob = _float(wdl.get("home") if wdl else None) or _float(probs.get("home_win")) or _float(rec.get("home_win_prob")) or 0.0
            draw_prob = _float(wdl.get("draw") if wdl else None) or _float(probs.get("draw")) or _float(rec.get("draw_prob")) or 0.0
            away_prob = _float(wdl.get("away") if wdl else None) or _float(probs.get("away_win")) or _float(rec.get("away_win_prob")) or 0.0

            # Confidence threshold
            conf_obj = rec.get("confidence") or {}
            conf_cal = _float(conf_obj.get("calibrated")) or _float(rec.get("confidence_score")) or 0.0
            if conf_cal is not None and conf_cal < min_confidence:
                continue

            # BTTS/Over-Under mapping
            btts_val = preds.get("btts") if isinstance(preds, dict) else None
            if isinstance(btts_val, dict):
                btts_prob = _float(btts_val.get("prob_btts_yes")) or _float(btts_val.get("probability"))
            else:
                btts_prob = _float(btts_val)
            ou_15 = preds.get("over_1_5") if isinstance(preds, dict) else None
            ou_25 = preds.get("over_2_5") if isinstance(preds, dict) else None
            ou_15_prob = _float(ou_15.get("probability") if isinstance(ou_15, dict) else ou_15)
            ou_25_prob = _float(ou_25.get("probability") if isinstance(ou_25, dict) else ou_25)

            metrics_obj = rec.get("metrics") or {}
            venue_val = rec.get("venue") or mi.get("venue") or mi.get("stadium") or ""
            model_val = rec.get("model") or rec.get("model_version")

            items.append({
                "match_id": rec.get("match_id") or mi.get("match_id"),
                "kickoff_utc": d_str,
                "league": league,
                "competition": comp,
                "home_team": teams.get("home") or mi.get("home_team_name"),
                "away_team": teams.get("away") or mi.get("away_team_name"),
                "venue": venue_val,
                "home_win_prob": home_prob,
                "draw_prob": draw_prob,
                "away_win_prob": away_prob,
                "btts_prob": btts_prob,
                "over_1_5_prob": ou_15_prob,
                "over_2_5_prob": ou_25_prob,
                "confidence": conf_cal,
                "model_version": model_val,
                "citations": [
                    {
                        "source": c.get("source"),
                        "url": c.get("url"),
                        "timestamp": c.get("timestamp") or c.get("verified_at")
                    } for c in citations if isinstance(c, dict)
                ],
                "citations_count": len(citations),
                "verified": verified_ok,
                "metrics": {
                    "scores": metrics_obj.get("scores"),
                    "assists": metrics_obj.get("assists"),
                    "fouls": metrics_obj.get("fouls"),
                    "cards": metrics_obj.get("cards")
                }
            })

        try:
            items.sort(key=lambda x: pd.to_datetime(x.get("kickoff_utc")).to_pydatetime())
        except Exception:
            pass

        return {
            "items": items,
            "count": len(items),
            "verified_only": verified_only,
            "timestamp": datetime.now().isoformat(),
            "source": "daily_jsonl"
        }
    except Exception as e:
        logger.error(f"Unified predictions (range) error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------
# Market line recommendations
# -----------------------


@app.get("/api/recommendations/markets/upcoming")
async def get_upcoming_market_recommendations(
    days: int = Query(7, ge=1, le=30),
    player_limit: int = Query(3, ge=1, le=10)
):
    """Provide line recommendations for upcoming matches across markets:
    Over/Under (1.5, 2.5), BTTS, and player to score/assist/carded based on recent stats.
    """
    try:
        # Base predictions
        preds = predictor.predict_upcoming_matches(days)
        if not preds:
            return {"matches": [], "count": 0, "timestamp": datetime.now().isoformat()}

        # Build team_id lookup
        team_id_map: Dict[str, int] = {}
        with sqlite3.connect(DB_PATH) as conn:
            try:
                cur = conn.cursor()
                cur.execute("SELECT team_id, team_name FROM teams")
                for row in cur.fetchall():
                    team_id_map[row[1]] = row[0]
            except Exception:
                team_id_map = {}

        def _top_players(team_name: Optional[str]) -> List[Dict[str, Any]]:
            if not team_name or team_name not in team_id_map:
                return []
            tid = team_id_map[team_name]
            try:
                with sqlite3.connect(DB_PATH) as conn:
                    q = (
                        """
                        SELECT s.player_id, p.player_name, s.games_played, s.goals_scored, s.assists,
                               s.yellow_cards, s.red_cards
                        FROM statistics s
                        JOIN players p ON s.player_id = p.player_id
                        WHERE s.team_id = ?
                        ORDER BY s.goals_scored DESC, s.assists DESC
                        LIMIT ?
                        """
                    )
                    df = pd.read_sql_query(q, conn, params=[tid, player_limit])
                players: List[Dict[str, Any]] = []
                for _, row in df.iterrows():
                    gp = max(1, int(row.get('games_played', 1) or 1))
                    goals = int(row.get('goals_scored', 0) or 0)
                    assists = int(row.get('assists', 0) or 0)
                    cards = int(row.get('yellow_cards', 0) or 0) + int(row.get('red_cards', 0) or 0)
                    players.append({
                        "player_id": int(row['player_id']),
                        "player_name": row.get('player_name'),
                        "rates": {
                            "score_per_game": round(goals / gp, 3),
                            "assist_per_game": round(assists / gp, 3),
                            "card_per_game": round(cards / gp, 3)
                        },
                        "recommendations": {
                            "anytime_scorer": {
                                "line": 0.5,
                                "direction": "Over" if (goals / gp) >= 0.35 else "Under",
                                "probability": round(min(0.95, max(0.05, goals / gp)), 3)
                            },
                            "assists": {
                                "line": 0.5,
                                "direction": "Over" if (assists / gp) >= 0.30 else "Under",
                                "probability": round(min(0.95, max(0.05, assists / gp)), 3)
                            },
                            "carded": {
                                "direction": "Yes" if (cards / gp) >= 0.30 else "No",
                                "probability": round(min(0.95, max(0.05, cards / gp)), 3)
                            }
                        }
                    })
                return players
            except Exception:
                return []

        matches_out: List[Dict[str, Any]] = []
        for p in preds:
            try:
                eg_home = float(p['expected_goals']['home'])
                eg_away = float(p['expected_goals']['away'])
                total_xg = eg_home + eg_away
                # Round suggested line to nearest 0.5
                suggested_ou_line = round(total_xg * 2) / 2.0
                ou_25 = p['over_under']['over_2.5']
                ou_15 = p['over_under']['over_1.5']
                btts = p['btts']

                matches_out.append({
                    "match": {
                        "home_team": p['match_info']['home_team_name'],
                        "away_team": p['match_info']['away_team_name'],
                        "date": p['match_info']['date']
                    },
                    "markets": {
                        "over_under": {
                            "suggested_line": suggested_ou_line,
                            "over_1.5": {
                                "probability": round(float(ou_15['probability']), 3),
                                "direction": ou_15['recommendation']
                            },
                            "over_2.5": {
                                "probability": round(float(ou_25['probability']), 3),
                                "direction": ou_25['recommendation']
                            }
                        },
                        "btts": {
                            "probability": round(float(btts['probability']), 3),
                            "direction": btts['recommendation']
                        },
                        "players": {
                            "home": _top_players(p['match_info']['home_team_name']),
                            "away": _top_players(p['match_info']['away_team_name'])
                        }
                    }
                })
            except Exception as e:
                logger.warning(f"Failed to build market recommendations for match: {e}")
                continue

        return {"matches": matches_out, "count": len(matches_out), "timestamp": datetime.now().isoformat()}
    except Exception as e:
        logger.error(f"Market recommendations error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8787)
