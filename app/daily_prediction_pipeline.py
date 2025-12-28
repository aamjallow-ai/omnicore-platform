"""
Daily Prediction Pipeline (enhanced)
Generates upcoming predictions for TODAY and upcoming days, verifies fixtures via multi-source
orchestrator (verification-first with ≥2 sources), emits Schema JSONL for dashboard consumption
with citations and metrics, and writes audit logs. Also exports Parquet and Markdown summary
under /dash per folder-wide operational rules.
"""

import os
import json
import sqlite3
from datetime import datetime, date
from typing import Dict, List, Any, Optional, Tuple
import logging

try:
    import pandas as pd
except Exception:
    pd = None  # Parquet export will be skipped if pandas unavailable

from .predict import FootballPredictor

# Import orchestrator from FootballAIPro package path if available
try:
    import sys
    if 'D:\\FootballAIPro\\data' not in sys.path:
        sys.path.append('D:\\FootballAIPro\\data')
    from multi_source_orchestrator import create_multi_source_orchestrator  # type: ignore
except Exception:
    create_multi_source_orchestrator = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _ensure_dir(path: str) -> None:
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> str:
    # Ensure parent directory
    _ensure_dir(os.path.dirname(path))
    with open(path, 'a', encoding='utf-8') as f:
        for rec in records:
            rec['generated_at'] = datetime.now().isoformat()
            f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    return path


def _write_audit_log(record: Dict[str, Any]) -> str:
    log_dir = os.path.join('D:/FootballAIPro', 'logs')
    _ensure_dir(log_dir)
    path = os.path.join(log_dir, 'pipeline_runs.jsonl')
    record.setdefault('timestamp', datetime.now().isoformat())
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path


def _today_str() -> str:
    return date.today().isoformat()


def _calibrate_confidence(home: float, draw: float, away: float, base: Optional[float]) -> Tuple[float, str]:
    """
    Simple calibration: blend predictor's base confidence with entropy of distribution.
    Method notes explain the approach concisely.
    """
    try:
        probs = [max(0.0, min(1.0, x)) for x in [home, draw, away]]
        total = sum(probs) or 1.0
        norm = [p / total for p in probs]
        # entropy low -> high confidence; scale to [0.4, 0.95]
        import math
        entropy = -sum(p * math.log(p + 1e-9) for p in norm)
        max_entropy = math.log(3.0)
        conf_from_entropy = 0.95 - 0.55 * (entropy / max_entropy)
        base_conf = float(base or 0.5)
        calibrated = max(0.05, min(0.99, 0.5 * base_conf + 0.5 * conf_from_entropy))
        notes = "Calibrated via entropy blend: 50% predictor base confidence + 50% distribution entropy score"
        return round(calibrated, 3), notes
    except Exception:
        return float(base or 0.5), "Calibration fallback: predictor base confidence"


def _gather_team_metrics(db_path: str, team_name: Optional[str]) -> Dict[str, Any]:
    """Aggregate basic team metrics from statistics table if available; fallback to empty metrics."""
    if not team_name:
        return {"scores": None, "assists": None, "fouls": None, "cards": None}
    try:
        with sqlite3.connect(db_path) as conn:
            cur = conn.cursor()
            # Resolve team_id by name
            cur.execute("SELECT team_id FROM teams WHERE team_name = ?", (team_name,))
            row = cur.fetchone()
            if not row:
                # Try legacy schema
                cur.execute("SELECT id FROM teams WHERE name = ?", (team_name,))
                row = cur.fetchone()
            if not row:
                return {"scores": None, "assists": None, "fouls": None, "cards": None}
            team_id = int(row[0])
            # Sum last N matches metrics (if table exists)
            try:
                q = (
                    """
                    SELECT SUM(goals_scored) as scores,
                           SUM(assists) as assists,
                           SUM(fouls_committed) as fouls,
                           SUM(yellow_cards) + SUM(red_cards) as cards
                    FROM statistics
                    WHERE team_id = ?
                    """
                )
                cur.execute(q, (team_id,))
                mrow = cur.fetchone()
                if not mrow:
                    return {"scores": None, "assists": None, "fouls": None, "cards": None}
                return {
                    "scores": int(mrow[0] or 0),
                    "assists": int(mrow[1] or 0),
                    "fouls": int(mrow[2] or 0),
                    "cards": int(mrow[3] or 0),
                }
            except Exception:
                return {"scores": None, "assists": None, "fouls": None, "cards": None}
    except Exception:
        return {"scores": None, "assists": None, "fouls": None, "cards": None}


def _export_parquet(records: List[Dict[str, Any]], out_path: str) -> Optional[str]:
    if not pd:
        logger.warning("pandas unavailable; skipping Parquet export")
        return None
    try:
        _ensure_dir(os.path.dirname(out_path))
        df = pd.DataFrame(records)
        # Prefer pyarrow if available
        try:
            df.to_parquet(out_path, engine="pyarrow", index=False)
        except Exception:
            df.to_parquet(out_path, engine="fastparquet", index=False)
        logger.info(f"Wrote Parquet: {out_path}")
        return out_path
    except Exception as e:
        logger.warning(f"Parquet export failed: {e}")
        return None


def _export_markdown_summary(records: List[Dict[str, Any]], out_path: str) -> Optional[str]:
    try:
        _ensure_dir(os.path.dirname(out_path))
        lines = [
            "  # Daily Dashboard Summary",
            f"Generated: {datetime.now().isoformat()}",
            "",
            "Today's fixtures with predictions and citations:",
            "",
        ]
        # sort by kickoff if available

        def _kickoff(rec):
            return rec.get('kickoff_utc') or rec.get('match_info', {}).get('date')
        for rec in sorted(records, key=_kickoff):
            mi = rec.get('match_info', {})
            home = mi.get('home_team_name') or rec.get('teams', {}).get('home')
            away = mi.get('away_team_name') or rec.get('teams', {}).get('away')
            kf = rec.get('kickoff_utc') or mi.get('date')
            league = rec.get('league') or mi.get('league')
            lines.append(f"- {home} vs {away} — {league or 'Unknown'} — {kf}")
            preds = rec.get('predictions') or {}
            wdl = preds.get('wdl') or {}
            lines.append(f"  - Win/Draw/Lose: H {wdl.get('home', 'N/A')} • D {wdl.get('draw', 'N/A')} • A {wdl.get('away', 'N/A')}")
            lines.append(f"  - BTTS: {preds.get('btts', 'N/A')} | Over 1.5: {preds.get('over_1_5', 'N/A')} | Over 2.5: {preds.get('over_2_5', 'N/A')}")  # noqa: E501
            cits = rec.get('citations') or []
            if cits:
                cite_str = "; ".join([f"{c.get('source')}" for c in cits])
                lines.append(f"  - Citations: {cite_str}")
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        logger.info(f"Wrote Markdown summary: {out_path}")
        return out_path
    except Exception as e:
        logger.warning(f"Markdown export failed: {e}")
        return None


def run_daily_pipeline(days: int = 7, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Run the enhanced daily pipeline: predictions + verification + JSONL + Parquet + Markdown + audit.
    Exports:
      - /data/daily_predictions.jsonl
      - /dash/daily_dashboard.parquet
      - /dash/index.md
    """
    try:
        predictor = FootballPredictor(db_path=db_path) if db_path else FootballPredictor()
        preds = predictor.predict_upcoming_matches(days)
        if not preds:
            audit = {
                'status': 'no_predictions',
                'days': days,
                'count': 0
            }
            _write_audit_log(audit)
            return {'status': 'no_predictions', 'count': 0, 'days': days}

        # Build fixtures for verification
        fixtures: List[Dict[str, Any]] = []
        for p in preds:
            mi = p.get('match_info', {})
            fixtures.append({
                'home_team_name': mi.get('home_team_name'),
                'away_team_name': mi.get('away_team_name'),
                'date': mi.get('date')
            })

        # Verify via orchestrator (if available)
        verifications: List[Dict[str, Any]] = []
        if create_multi_source_orchestrator is not None:
            try:
                orch = create_multi_source_orchestrator()
                verifications = orch.verify_fixtures(fixtures)
            except Exception as e:
                logger.warning(f"Verification failed: {e}")
                verifications = []
        else:
            logger.warning("Multi-source orchestrator unavailable; skipping verification")

        # Map verification by key (home-away-date)
        ver_map: Dict[str, Dict[str, Any]] = {}
        for v in verifications:
            fx = v.get('fixture', {})
            key = f"{fx.get('home_team_name')}|{fx.get('away_team_name')}|{fx.get('date')}"
            ver_map[key] = v.get('verified', {})

        # Prepare Schema JSONL records with citations, metrics, predictions
        out_records: List[Dict[str, Any]] = []
        today_iso = _today_str()
        for p in preds:
            try:
                mi = p.get('match_info', {})
                key = f"{mi.get('home_team_name')}|{mi.get('away_team_name')}|{mi.get('date')}"
                ver = ver_map.get(key, {})
                citations = ver.get('citations') or []
                # Verification-first: require ≥2 citations; otherwise, mark insufficient
                verified_ok = isinstance(citations, list) and len(citations) >= 2

                # Outcome probabilities
                probs = p.get('outcome_probabilities') or {}
                h = float(probs.get('home_win') or p.get('home_win_prob') or 0.0)
                d = float(probs.get('draw') or p.get('draw_prob') or 0.0)
                a = float(probs.get('away_win') or p.get('away_win_prob') or 0.0)
                base_conf = float(p.get('confidence_score') or 0.5)
                calibrated_conf, method_notes = _calibrate_confidence(h, d, a, base_conf)

                # Team metrics (aggregate)
                dbp = getattr(predictor, 'db_path', None) or os.environ.get('FOOTBALL_DB_PATH', '')
                home_metrics = _gather_team_metrics(dbp, mi.get('home_team_name'))
                away_metrics = _gather_team_metrics(dbp, mi.get('away_team_name'))
                combined_metrics = {
                    'scores': (home_metrics.get('scores') or 0) + (away_metrics.get('scores') or 0),
                    'assists': (home_metrics.get('assists') or 0) + (away_metrics.get('assists') or 0),
                    'fouls': (home_metrics.get('fouls') or 0) + (away_metrics.get('fouls') or 0),
                    'cards': (home_metrics.get('cards') or 0) + (away_metrics.get('cards') or 0),
                }

                record: Dict[str, Any] = {
                    'match_id': mi.get('match_id'),
                    'competition': mi.get('league'),
                    'league': mi.get('league'),
                    'kickoff_utc': mi.get('date'),
                    'teams': {
                        'home': mi.get('home_team_name'),
                        'away': mi.get('away_team_name'),
                    },
                    'predictions': {},
                    'metrics': combined_metrics,
                    'confidence': {
                        'calibrated': calibrated_conf,
                        'method_notes': method_notes
                    },
                    'citations': [
                        {
                            'source': c.get('source'),
                            'url': c.get('url'),
                            'matched_text': c.get('matched_text'),
                            'dataset_version': 'v1',
                            'timestamp': datetime.now().isoformat()
                        } for c in citations
                    ],
                    'audit': {
                        'verification_confidence': ver.get('confidence'),
                        'conflicts': ver.get('fields')
                    },
                    'match_info': mi,  # include original for downstream compatibility
                }

                if verified_ok:
                    # Populate predictions per schema
                    record['predictions'] = {
                        'btts': p.get('btts', {}).get('prob_btts_yes') if isinstance(p.get('btts'), dict) else p.get('btts'),
                        'wdl': {
                            'home': h,
                            'draw': d,
                            'away': a
                        },
                        'over_1_5': p.get('over_under', {}).get('over_1_5') if isinstance(p.get('over_under'), dict) else None,
                        'over_2_5': p.get('over_under', {}).get('over_2_5') if isinstance(p.get('over_under'), dict) else None
                    }
                else:
                    # Fail closed: insufficient verified data
                    record['predictions'] = {
                        'btts': None,
                        'wdl': None,
                        'over_1_5': None,
                        'over_2_5': None,
                        'message': 'insufficient verified data'
                    }
                    record.setdefault('audit', {})['risk'] = 'fail_closed_missing_citations'

                out_records.append(record)
            except Exception as e:
                logger.warning(f"Record build failed: {e}")
                continue

        # Exports
        data_out = 'D:/data/daily_predictions.jsonl'
        dash_parquet = 'D:/dash/daily_dashboard.parquet'
        dash_md = 'D:/dash/index.md'

        _write_jsonl(data_out, out_records)

        # Also write to legacy dashboard outputs for backward compatibility
        out_dir = os.path.join('outputs', 'dashboard')
        _ensure_dir(out_dir)
        legacy_out = os.path.join(out_dir, 'predictions_daily.jsonl')
        _write_jsonl(legacy_out, out_records)

        # Parquet summary for dashboard
        _export_parquet(out_records, dash_parquet)
        # Markdown summary
        _export_markdown_summary(out_records, dash_md)

        # Export verifications separately if orchestrator exists
        verification_path: Optional[str] = None
        try:
            if create_multi_source_orchestrator is not None and verifications:
                orch = create_multi_source_orchestrator()
                verification_path = orch.export_verification_jsonl(verifications)
        except Exception:
            verification_path = None

        # Audit
        today_count = sum(1 for r in out_records if (r.get('kickoff_utc') or '').startswith(today_iso))
        audit = {
            'status': 'ok',
            'days': days,
            'count': len(out_records),
            'today_count': today_count,
            'jsonl_path': data_out,
            'legacy_jsonl_path': legacy_out,
            'parquet_path': dash_parquet,
            'markdown_path': dash_md,
            'verification_path': verification_path
        }
        _write_audit_log(audit)
        return audit
    except Exception as e:
        audit = {
            'status': 'error',
            'error': str(e),
            'days': days
        }
        _write_audit_log(audit)
        return audit


if __name__ == "__main__":
    # Minimal CLI to run the pipeline directly
    import argparse
    parser = argparse.ArgumentParser(description="Run the enhanced daily prediction pipeline")
    parser.add_argument("--days", type=int, default=int(os.environ.get("PIPELINE_DAYS", 7)),
                        help="Number of upcoming days to predict (default: 7 or PIPELINE_DAYS env)")
    parser.add_argument("--db-path", type=str, default=os.environ.get("FOOTBALL_DB_PATH"),
                        help="Optional path to the football database")
    args = parser.parse_args()

    result = run_daily_pipeline(days=args.days, db_path=args.db_path)
    try:
        print(json.dumps(result, indent=2))
    except Exception:
        print(result)
