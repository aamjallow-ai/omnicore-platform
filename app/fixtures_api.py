from fastapi import APIRouter, HTTPException, Query
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from .database_config import get_database_path

router = APIRouter(prefix="", tags=["fixtures"])

DB_PATH = get_database_path()


@router.get("/fixtures/today")
async def get_today_fixtures(league: Optional[str] = Query(None)):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        start_utc = datetime.utcnow().date().isoformat()
        end_utc = (datetime.utcnow().date() + timedelta(days=1)).isoformat()
        view_sql = (
            """
            SELECT m.id as match_id,
                   m.match_date,
                   m.league,
                   ht.name as home_name,
                   at.name as away_name
            FROM matches_v m
            JOIN teams_v ht ON m.home_team_id = ht.id
            JOIN teams_v at ON m.away_team_id = at.id
            WHERE m.match_date >= ? AND m.match_date < ?
            """
        )
        base_sql = (
            """
            SELECT m.id as match_id,
                   m.match_date,
                   m.league,
                   ht.name as home_name,
                   at.name as away_name
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.id
            JOIN teams at ON m.away_team_id = at.id
            WHERE m.match_date >= ? AND m.match_date < ?
            """
        )
        params: List[Any] = [start_utc, end_utc]
        if league:
            view_sql += " AND m.league = ?"
            base_sql += " AND m.league = ?"
            params.append(league)
        view_sql += " ORDER BY m.match_date ASC"
        base_sql += " ORDER BY m.match_date ASC"
        try:
            cursor.execute(view_sql, params)
            rows = cursor.fetchall()
        except sqlite3.OperationalError:
            cursor.execute(base_sql, params)
            rows = cursor.fetchall()
        fixtures: List[Dict[str, Any]] = []
        for r in rows:
            fixtures.append({
                "match_id": r[0],
                "match_date": r[1],
                "league": r[2],
                "venue": "TBD",
                "status": "scheduled",
                "home_name": r[3],
                "away_name": r[4],
            })
        conn.close()
        return {
            "fixtures": fixtures,
            "count": len(fixtures),
            "date": start_utc,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fixtures/today_verified")
async def get_today_verified_fixtures():
    try:
        from .scrapers import update_get_all_today_fixtures_with_caching
        sources = update_get_all_today_fixtures_with_caching()
        items: List[Dict[str, Any]] = []
        seen: Dict[str, Dict[str, Any]] = {}
        for src, fixtures in sources.items():
            for f in fixtures:
                home = f.get("home") or f.get("home_team") or f.get("home_name")
                away = f.get("away") or f.get("away_team") or f.get("away_name")
                league = f.get("league") or "Unknown"
                kickoff = f.get("kickoff") or f.get("kickoff_time") or f.get("match_date")
                key = f"{home}|{away}|{league}|{kickoff}"
                if key not in seen:
                    seen[key] = {
                        "home_team": home,
                        "away_team": away,
                        "league": league,
                        "kickoff": kickoff,
                        "sources": [src],
                    }
                else:
                    seen[key]["sources"].append(src)
        for v in seen.values():
            v["verified"] = len(set(v["sources"])) >= 2
            items.append(v)
        return {
            "fixtures": items,
            "count": len(items),
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fixtures/diagnostics")
async def get_fixtures_diagnostics():
    try:
        from .scrapers import update_get_all_today_fixtures_with_caching
        sources = update_get_all_today_fixtures_with_caching()
        stats: Dict[str, Any] = {}
        total = 0
        for src, fixtures in sources.items():
            c = len(fixtures)
            stats[src] = {"count": c}
            total += c
        return {
            "total": total,
            "per_source": stats,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
