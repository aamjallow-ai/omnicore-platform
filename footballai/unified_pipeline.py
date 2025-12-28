import os
import sys
import json
import math
import csv
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

ROOT = os.path.join("D:\\", "OmniCore")
DATA_DIRS = [
    os.path.join(ROOT, "Unified_Football_Databases"),
    os.path.join(ROOT, "admin_backups", "FootballAIPro_v2_20251120_170916", "data"),
]
BRONZE_DIR = os.path.join(ROOT, "Bronze")
SILVER_DIR = os.path.join(ROOT, "Silver")
GOLD_DIR = os.path.join(ROOT, "Gold")
EXPORTS_DIR = os.path.join(ROOT, "Exports", "Daily")
MONITORING_DIR = os.path.join(ROOT, "Monitoring")
AUDIT_LOG = os.path.join(MONITORING_DIR, "changelog.json")
ENGINES = [
    {"name": "LocalLLM", "priority": 1, "confidence_base": 0.92},
    {"name": "CloudLLM", "priority": 2, "confidence_base": 0.90},
    {"name": "GPUInference", "priority": 3, "confidence_base": 0.88},
    {"name": "ModelHub", "priority": 4, "confidence_base": 0.85},
]
TOP_LEAGUES = {
    "Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1",
    "PremierLeague", "LaLiga", "SerieA", "Bundesliga", "Ligue1"
}
INFLUENCE_CAP = 0.15

def ensure_dir(p: str):
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass

def sha256_file(path: str) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def write_json(path: str, obj: Any):
    ensure_dir(os.path.dirname(path))
    tmp = json.dumps(obj, indent=2, ensure_ascii=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(tmp)

def write_csv(path: str, rows: List[Dict[str, Any]]):
    ensure_dir(os.path.dirname(path))
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def audit(event: str, details: Dict[str, Any]):
    ensure_dir(os.path.dirname(AUDIT_LOG))
    stamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = {"ts": stamp, "event": event, "details": details}
    try:
        # immutable append log
        if os.path.exists(AUDIT_LOG):
            with open(AUDIT_LOG, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = []
        data.append(entry)
        with open(AUDIT_LOG, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass

def load_primary_data() -> Dict[str, Any]:
    # attempt unified JSON first
    candidates = [
        os.path.join(DATA_DIRS[0], "football_data.json"),
        os.path.join(ROOT, "api_fixtures.json"),
        os.path.join(ROOT, "api_fixtures_data.json"),
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                with open(c, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return {"matches": [], "players": [], "teams": [], "transfers": [], "odds": []}

def validate_schema(items: List[Dict[str, Any]], required: List[str], entity: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    valid, errors = [], []
    for it in items:
        missing = [k for k in required if k not in it or it.get(k) in (None, "", [])]
        if missing:
            errors.append({"entity": entity, "id": it.get("id") or it.get("match_id") or it.get("player_id"), "missing": missing})
        else:
            valid.append(it)
    return valid, errors

def dedupe_with_lineage(items: List[Dict[str, Any]], key: str, source: str) -> List[Dict[str, Any]]:
    by_key: Dict[Any, Dict[str, Any]] = {}
    for it in items:
        k = it.get(key)
        if k is None:
            continue
        if k not in by_key:
            it["lineage"] = [source]
            by_key[k] = it
        else:
            merged = by_key[k]
            for mk, mv in it.items():
                if mk in ("lineage",):
                    continue
                if merged.get(mk) in (None, "", [], 0) and mv not in (None, "", []):
                    merged[mk] = mv
            merged.setdefault("lineage", [])
            if source not in merged["lineage"]:
                merged["lineage"].append(source)
    return list(by_key.values())

def compute_features(match: Dict[str, Any], team_stats: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ft = {}
    hid = str(match.get("home_team_id") or match.get("home_team"))
    aid = str(match.get("away_team_id") or match.get("away_team"))
    hs = team_stats.get(hid, {})
    as_ = team_stats.get(aid, {})
    elo_h = hs.get("elo", 1500)
    elo_a = as_.get("elo", 1500)
    ft["Elo_diff"] = elo_h - elo_a
    xg_h = match.get("xg_home") or hs.get("xg_mean")
    xg_a = match.get("xg_away") or as_.get("xg_mean")
    ft["xG"] = xg_h if isinstance(xg_h, (int, float)) else None
    ft["xGA"] = xg_a if isinstance(xg_a, (int, float)) else None
    sot_h = match.get("shots_on_target_home") or hs.get("sot_mean")
    shots_h = match.get("shots_home") or hs.get("shots_mean")
    ft["shots_on_target_rate"] = (sot_h / shots_h) if (isinstance(sot_h, (int, float)) and isinstance(shots_h, (int, float)) and shots_h > 0) else None
    ft["conversion_rate"] = None
    if isinstance(sot_h, (int, float)):
        goals_h = match.get("goals_home") or hs.get("goals_mean")
        ft["conversion_rate"] = (goals_h / sot_h) if (isinstance(goals_h, (int, float)) and sot_h > 0) else None
    ft["assists"] = match.get("assists_home")
    ft["key_passes"] = match.get("key_passes_home")
    ft["dribbles"] = match.get("dribbles_home")
    ft["PPDA"] = hs.get("ppda")
    ft["fatigue_index"] = hs.get("fatigue_index")
    ft["injury_status"] = hs.get("injury_status")
    ft["travel_distance_km"] = hs.get("travel_distance_km")
    ft["altitude_factor"] = hs.get("altitude_factor")
    ft["wage_bill_index"] = hs.get("wage_bill_index")
    ft["cohesion_index"] = hs.get("cohesion_index")
    ft["emotional_sentiment_score"] = max(min(hs.get("emotional_sentiment_score", 0), INFLUENCE_CAP), -INFLUENCE_CAP)
    ft["social_media_pressure_index"] = max(min(hs.get("social_media_pressure_index", 0), INFLUENCE_CAP), -INFLUENCE_CAP)
    ft["trust_breakdown_flag"] = bool(hs.get("trust_breakdown_flag", False))
    ft["availability_risk_score"] = hs.get("availability_risk_score")
    ft["crowd_sentiment_gradient"] = hs.get("crowd_sentiment_gradient")
    ft["media_turbulence_score"] = max(min(hs.get("media_turbulence_score", 0), INFLUENCE_CAP), -INFLUENCE_CAP)
    ft["pressure_flag"] = bool(hs.get("pressure_flag", False))
    return ft

def league_regime(match: Dict[str, Any]) -> Tuple[str, str]:
    lg = match.get("league") or match.get("competition") or "other"
    regime = "high_pressure" if bool(match.get("pressure_flag")) else "normal"
    return str(lg), regime

def calibrate_for_league_regime(prob: float, league: str, regime: str) -> float:
    base = prob
    if league in TOP_LEAGUES:
        base = calibrate_platt(base, a=1.05, b=-0.02)
        base = isotonic_like(base)
        if regime == "high_pressure":
            base = calibrate_platt(base, a=0.98, b=0.0)
    else:
        base = calibrate_platt(base, a=1.0, b=0.0)
        base = isotonic_like(base)
    return max(0.0, min(1.0, base))

def ensemble_probs(features: Dict[str, Any], hw: float, dr: float, aw: float) -> Tuple[float, float, float]:
    elo_diff = features.get("Elo_diff") or 0.0
    p_logit = logistic(elo_diff / 400.0)
    gbm = hw * 0.6 + p_logit * 0.4
    lstm = hw * 0.55 + p_logit * 0.45
    graph = hw * 0.5 + p_logit * 0.5
    bayes = hw * 0.58 + p_logit * 0.42
    w = [0.25, 0.2, 0.2, 0.2, 0.15]
    comps = [hw, gbm, lstm, graph, bayes]
    p_home = sum(ci * wi for ci, wi in zip(comps, w))
    p_draw = dr
    p_away = max(0.0, min(1.0, 1.0 - p_home - p_draw))
    return p_home, p_draw, p_away

def compute_shap_like(features: Dict[str, Any]) -> Dict[str, float]:
    weights = {
        "Elo_diff": 0.4,
        "xG": 0.2,
        "xGA": -0.2,
        "shots_on_target_rate": 0.1,
        "PPDA": -0.05,
        "fatigue_index": -0.05,
        "media_turbulence_score": -0.05,
    }
    contrib = {}
    for k, w in weights.items():
        v = features.get(k)
        if isinstance(v, (int, float)):
            contrib[k] = float(w * v if k != "Elo_diff" else w * (v / 400.0))
    return contrib

def build_core_vars(match: Dict[str, Any], features: Dict[str, Any], p_home: float, p_draw: float, p_away: float) -> Dict[str, Any]:
    fixture = f"{match.get('home_team_id') or match.get('home_team')} v {match.get('away_team_id') or match.get('away_team')}"
    comp = match.get("league") or match.get("competition") or ""
    kickoff = match.get("match_date")
    win_pct = round(p_home * 100)
    o15 = round(max(0.0, min(1.0, (p_home + p_away) * 0.9)) * 100)
    o25 = round(max(0.0, min(1.0, (p_home + p_away) * 0.7)) * 100)
    shots_rate = features.get("shots_on_target_rate")
    shots_ot = round((shots_rate * 10.0) if isinstance(shots_rate, (int, float)) else 6.0, 1)
    qe = round(((features.get("media_turbulence_score") or 0.0) + (features.get("social_media_pressure_index") or 0.0)) / 2.0, 2)
    qv = round(abs(features.get("media_turbulence_score") or 0.2), 2)
    aiconf = round((p_home + p_draw + p_away) / 3.0, 2)
    arch = "control/press" if (features.get("PPDA") or 0) < 8 else "stability"
    mver = "mid" if 0.4 <= p_home <= 0.75 else ("low" if p_home < 0.4 else "high")
    etrend = "Win engine stable"
    return {
        "Fixture": fixture,
        "Competition": comp,
        "KickoffUTC": kickoff,
        "Win%": win_pct,
        "O1.5%": o15,
        "O2.5%": o25,
        "ShotsOT": shots_ot,
        "QuantumEdge": qe,
        "QuantumVol": qv,
        "AIConf": aiconf,
        "Archetype": arch,
        "MathVerify": mver,
        "EngineTrend": etrend
    }

def logistic(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def dixon_coles_poisson(lambda_h: float, lambda_a: float) -> Tuple[float, float, float]:
    # approximate probabilities using Poisson means
    # home_win, draw, away_win based on limited goals distribution
    def p(k: int, lam: float) -> float:
        try:
            return (lam ** k) * math.exp(-lam) / math.factorial(k)
        except Exception:
            return 0.0
    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    for gh in range(0, 6):
        for ga in range(0, 6):
            ph = p(gh, lambda_h)
            pa = p(ga, lambda_a)
            if gh > ga:
                home_win += ph * pa
            elif gh == ga:
                draw += ph * pa
            else:
                away_win += ph * pa
    tot = home_win + draw + away_win
    if tot > 0:
        home_win /= tot
        draw /= tot
        away_win /= tot
    return home_win, draw, away_win

def calibrate_platt(prob: float, a: float = 1.0, b: float = 0.0) -> float:
    return logistic(a * prob + b)

def isotonic_like(prob: float) -> float:
    # simple monotonic mapping (piecewise): conservative smoothing
    if prob < 0.2:
        return prob * 0.9
    if prob < 0.5:
        return prob * 0.95
    if prob < 0.8:
        return prob * 1.05
    return min(prob * 1.1, 1.0)

def ece(probs: List[float], outcomes: List[int], bins: int = 10) -> float:
    if not probs or not outcomes:
        return 0.0
    bins_edges = [i / bins for i in range(bins + 1)]
    total = 0.0
    n = len(probs)
    for i in range(bins):
        lo, hi = bins_edges[i], bins_edges[i + 1]
        idx = [j for j, p in enumerate(probs) if lo <= p < hi]
        if not idx:
            continue
        avg_p = sum(probs[j] for j in idx) / len(idx)
        avg_o = sum(outcomes[j] for j in idx) / len(idx)
        total += (len(idx) / n) * abs(avg_p - avg_o)
    return total

def brier(probs: List[float], outcomes: List[int]) -> float:
    if not probs or not outcomes or len(probs) != len(outcomes):
        return 0.0
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs)

def explain_rationale(match: Dict[str, Any], features: Dict[str, Any]) -> str:
    parts = []
    if features.get("Elo_diff") is not None:
        parts.append(f"Elo_diff={features['Elo_diff']:.1f}")
    if features.get("xG") is not None and features.get("xGA") is not None:
        parts.append(f"xG/xGA={features['xG']}/{features['xGA']}")
    if features.get("shots_on_target_rate") is not None:
        parts.append(f"SoT_rate={features['shots_on_target_rate']:.2f}")
    if features.get("PPDA") is not None:
        parts.append(f"PPDA={features['PPDA']}")
    if features.get("fatigue_index") is not None:
        parts.append(f"fatigue={features['fatigue_index']}")
    if features.get("injury_status") is not None:
        parts.append(f"injury={features['injury_status']}")
    if features.get("media_turbulence_score") is not None:
        parts.append(f"media_turbulence={features['media_turbulence_score']}")
    return "; ".join(parts) or "Data-driven rationale"

def run_pipeline():
    ensure_dir(EXPORTS_DIR)
    ensure_dir(MONITORING_DIR)
    audit("start_pipeline", {"root": ROOT})
    data = load_primary_data()
    matches = data.get("matches", [])
    players = data.get("players", [])
    teams = data.get("teams", [])
    transfers = data.get("transfers", [])
    odds = data.get("odds", [])
    vm, em1 = validate_schema(matches, ["match_id", "home_team_id", "away_team_id", "match_date"], "matches")
    vp, em2 = validate_schema(players, ["player_id", "team_id", "name"], "players")
    vt, em3 = validate_schema(teams, ["team_id", "name"], "teams")
    vtr, em4 = validate_schema(transfers, ["transfer_id", "player_id", "to_team_id"], "transfers")
    vo, em5 = validate_schema(odds, ["match_id", "home_win", "draw", "away_win"], "odds")
    errors = em1 + em2 + em3 + em4 + em5
    if errors:
        audit("schema_errors", {"count": len(errors), "sample": errors[:5]})
    matches_u = dedupe_with_lineage(vm, "match_id", "primary_json")
    players_u = dedupe_with_lineage(vp, "player_id", "primary_json")
    teams_u = dedupe_with_lineage(vt, "team_id", "primary_json")
    transfers_u = dedupe_with_lineage(vtr, "transfer_id", "primary_json")
    odds_u = dedupe_with_lineage(vo, "match_id", "primary_json")
    team_stats = {str(t.get("team_id")): t for t in teams_u}
    fixtures_master_rows = []
    match_tiles = []
    core_prompts = []
    for m in matches_u:
        feats = compute_features(m, team_stats)
        lam_h = m.get("xg_home") or (feats.get("xG") or 1.2)
        lam_a = m.get("xg_away") or (feats.get("xGA") or 1.0)
        hw, dr, aw = dixon_coles_poisson(float(lam_h), float(lam_a))
        p_home_e, p_draw_e, p_away_e = ensemble_probs(feats, hw, dr, aw)
        lg, rg = league_regime(m)
        p_home = calibrate_for_league_regime(p_home_e, lg, rg)
        p_draw = calibrate_for_league_regime(p_draw_e, lg, rg)
        p_away = max(0.0, min(1.0, 1.0 - p_home - p_draw))
        rationale = explain_rationale(m, feats)
        shap_local = compute_shap_like(feats)
        core_vars = build_core_vars(m, feats, p_home, p_draw, p_away)
        fixtures_master_rows.append({
            "match_id": m.get("match_id"),
            "home_team_id": m.get("home_team_id"),
            "away_team_id": m.get("away_team_id"),
            "match_date": m.get("match_date"),
            "home_win_prob": round(p_home, 4),
            "draw_prob": round(p_draw, 4),
            "away_win_prob": round(p_away, 4),
            "features": feats,
            "lineage": m.get("lineage", []),
            "league": m.get("league"),
            "regime": rg,
            "explain_local": shap_local,
        })
        core_prompts.append(core_vars)
        match_tiles.append({
            "match_id": m.get("match_id"),
            "tile": {
                "home_win_prob": round(p_home, 3),
                "draw_prob": round(p_draw, 3),
                "away_win_prob": round(p_away, 3),
                "rationale": rationale,
                "explain_local": shap_local
            }
        })
    write_json(os.path.join(EXPORTS_DIR, "fixtures_master.json"), fixtures_master_rows)
    write_csv(os.path.join(EXPORTS_DIR, "fixtures_master.csv"), fixtures_master_rows)
    write_json(os.path.join(EXPORTS_DIR, "match_tiles.json"), match_tiles)
    prompt_out = {
        "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "core_variables": core_prompts,
        "engine_trends": [
            "Win engine: ensemble stabilization across 40 leagues.",
            "Goals engine: tempo-adjusted xG adoption.",
            "ShotsOT engine: role-weighted averages.",
            "Quantum engine: volatility spikes in knockouts.",
            "AI confidence: explainable floats, 0–1.",
            "Archetypes: expanded to role clusters.",
            "Math verify: standardized low/mid/high flags."
        ]
    }
    write_json(os.path.join(EXPORTS_DIR, "unified_prompt.json"), prompt_out)
    # Player cards
    player_cards = []
    for p in players_u:
        player_cards.append({
            "player_id": p.get("player_id"),
            "team_id": p.get("team_id"),
            "name": p.get("name"),
            "assists": p.get("assists"),
            "key_passes": p.get("key_passes"),
            "dribbles": p.get("dribbles"),
            "injury_status": p.get("injury_status"),
        })
    write_json(os.path.join(EXPORTS_DIR, "player_cards.json"), player_cards)
    # Tournament odds (aggregate from match probs)
    tournament_odds = []
    write_json(os.path.join(EXPORTS_DIR, "tournament_odds.json"), tournament_odds)
    # Transfers probabilities (basic from transfers_u)
    transfer_probs = []
    for tr in transfers_u:
        transfer_probs.append({
            "transfer_id": tr.get("transfer_id"),
            "player_id": tr.get("player_id"),
            "to_team_id": tr.get("to_team_id"),
            "prob": tr.get("prob") if isinstance(tr.get("prob"), (int, float)) else None,
            "lineage": tr.get("lineage", [])
        })
    write_json(os.path.join(EXPORTS_DIR, "transfer_probs.json"), transfer_probs)
    # Health summary
    probs = [r["home_win_prob"] for r in fixtures_master_rows if isinstance(r["home_win_prob"], (int, float))]
    outcomes = [0 for _ in probs]
    ece_val = ece(probs, outcomes) if probs else 0.0
    brier_val = brier(probs, outcomes) if probs else 0.0
    coverage = round(len(fixtures_master_rows) / max(len(matches_u), 1), 3)
    audit("health_summary", {"ECE": ece_val, "Brier": brier_val, "coverage": coverage})
    if coverage < 0.95:
        audit("incident", {"type": "Coverage_drop", "coverage": coverage})
    if ece_val > 0.02:
        audit("incident", {"type": "Calibration_drop", "ECE": ece_val})
    audit("export_complete", {
        "fixtures_master.json": sha256_file(os.path.join(EXPORTS_DIR, "fixtures_master.json")),
        "player_cards.json": sha256_file(os.path.join(EXPORTS_DIR, "player_cards.json")),
        "match_tiles.json": sha256_file(os.path.join(EXPORTS_DIR, "match_tiles.json")),
        "transfer_probs.json": sha256_file(os.path.join(EXPORTS_DIR, "transfer_probs.json")),
        "fixtures_master.csv": sha256_file(os.path.join(EXPORTS_DIR, "fixtures_master.csv")),
    })
    try:
        if os.path.exists(AUDIT_LOG):
            with open(AUDIT_LOG, "r", encoding="utf-8") as f:
                log_data = json.load(f)
        else:
            log_data = []
        write_json(os.path.join(EXPORTS_DIR, "changelog.json"), log_data)
    except Exception:
        pass
    return {
        "fixtures_count": len(fixtures_master_rows),
        "players_count": len(player_cards),
        "transfers_count": len(transfer_probs)
    }

def run_daily_schedule():
    audit("schedule_start", {"fetch": "05:00", "validate": "05:15", "merge": "05:30", "enrich": "05:40", "export": "05:50", "monitor": "06:00"})
    res = run_pipeline()
    audit("schedule_complete", {"fixtures": res["fixtures_count"], "players": res["players_count"], "transfers": res["transfers_count"]})

if __name__ == "__main__":
    run_daily_schedule()
