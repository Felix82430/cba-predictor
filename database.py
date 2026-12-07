"""
CBA 量化预测与赛后复盘系统 — 独立 SQLite 持久化层（与 NBA/足球物理隔离）
内置防截断、赛前赔率严格对齐、锁单优先、5000 场全量复盘与 7 天草稿清理护栏。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from config import DB_PATH, ensure_dirs
from data_sources.cba_feeds import power_devig_2way
from data_sources.cba_teams import CBA_TEAMS


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,
                cba_schedule_id TEXT,
                stage_tag TEXT DEFAULT '常规赛',
                home_abbr TEXT NOT NULL,
                away_abbr TEXT NOT NULL,
                home_team_en TEXT NOT NULL,
                away_team_en TEXT NOT NULL,
                home_team_cn TEXT NOT NULL,
                away_team_cn TEXT NOT NULL,
                home_conf TEXT DEFAULT 'NORTH',
                away_conf TEXT DEFAULT 'NORTH',
                home_record TEXT DEFAULT '',
                away_record TEXT DEFAULT '',
                kickoff_utc TEXT NOT NULL,
                kickoff_bjt TEXT NOT NULL,
                status TEXT DEFAULT 'SCHEDULED',
                home_score INTEGER,
                away_score INTEGER,
                linescores_json TEXT DEFAULT '{}',
                venue TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS odds_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                captured_at TEXT NOT NULL,
                source TEXT DEFAULT 'Kambi',
                home_ml REAL,
                away_ml REAL,
                home_implied REAL,
                away_implied REAL,
                spread_home REAL,
                spread_home_odds REAL,
                spread_away_odds REAL,
                over_under_line REAL,
                over_odds REAL,
                under_odds REAL,
                FOREIGN KEY (game_id) REFERENCES games(game_id)
            );
            CREATE INDEX IF NOT EXISTS idx_cba_odds_gid ON odds_snapshots(game_id, captured_at);

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                stage TEXT DEFAULT 'PREMATCH',
                is_locked INTEGER DEFAULT 0,
                model_version TEXT DEFAULT 'cba-v1.5',
                created_at TEXT NOT NULL,
                base_home_pts REAL NOT NULL,
                base_away_pts REAL NOT NULL,
                base_margin REAL NOT NULL,
                base_total REAL NOT NULL,
                fatigue_delta REAL DEFAULT 0.0,
                injury_delta REAL DEFAULT 0.0,
                manual_delta REAL DEFAULT 0.0,
                final_home_pts REAL NOT NULL,
                final_away_pts REAL NOT NULL,
                final_margin REAL NOT NULL,
                final_total REAL NOT NULL,
                prob_home REAL NOT NULL,
                prob_away REAL NOT NULL,
                recommended_ml TEXT NOT NULL,
                spread_line REAL,
                spread_pick TEXT,
                spread_prob REAL,
                spread_edge REAL,
                total_line REAL,
                total_pick TEXT,
                total_prob REAL,
                total_edge REAL,
                margin_bands_json TEXT DEFAULT '[]',
                market_prob_home REAL,
                market_prob_away REAL,
                traffic_light TEXT DEFAULT 'YELLOW',
                traffic_note TEXT DEFAULT '',
                odds_trend_note TEXT DEFAULT '',
                confidence_score REAL DEFAULT 50.0,
                confidence_tier TEXT DEFAULT '',
                intel_items_json TEXT DEFAULT '[]',
                fatigue_json TEXT DEFAULT '{}',
                injuries_json TEXT DEFAULT '{}',
                value_ev_json TEXT DEFAULT '{}',
                summary_text TEXT DEFAULT '',
                pushed_feishu INTEGER DEFAULT 0,
                FOREIGN KEY (game_id) REFERENCES games(game_id)
            );
            CREATE INDEX IF NOT EXISTS idx_cba_pred_gid ON predictions(game_id, id);

            CREATE TABLE IF NOT EXISTS post_match_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT UNIQUE NOT NULL,
                prediction_id INTEGER NOT NULL,
                reviewed_at TEXT NOT NULL,
                actual_home_score INTEGER NOT NULL,
                actual_away_score INTEGER NOT NULL,
                actual_margin INTEGER NOT NULL,
                actual_total INTEGER NOT NULL,
                ml_hit INTEGER NOT NULL,
                spread_hit INTEGER,
                total_hit INTEGER,
                band_top2_hit INTEGER NOT NULL,
                brier_score REAL NOT NULL,
                margin_abs_err REAL NOT NULL,
                total_abs_err REAL NOT NULL,
                ml_odds REAL,
                ml_profit REAL,
                spread_profit REAL,
                total_profit REAL,
                confidence_score REAL DEFAULT 50.0,
                attribution_type TEXT NOT NULL,
                root_cause_analysis TEXT NOT NULL,
                tuning_suggestion TEXT DEFAULT '',
                FOREIGN KEY (game_id) REFERENCES games(game_id)
            );

            CREATE TABLE IF NOT EXISTS parlay_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_day TEXT NOT NULL,
                parlay_name TEXT NOT NULL,
                parlay_kind TEXT NOT NULL,
                legs_json TEXT NOT NULL,
                combined_odds REAL,
                created_at TEXT NOT NULL,
                UNIQUE(match_day, parlay_name)
            );

            CREATE TABLE IF NOT EXISTS backtest_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                date_from TEXT NOT NULL,
                date_to TEXT NOT NULL,
                total_games INTEGER NOT NULL,
                ml_accuracy REAL NOT NULL,
                brier_score REAL NOT NULL,
                margin_mae REAL NOT NULL,
                total_mae REAL NOT NULL,
                details_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS auto_push_logs (
                push_key TEXT PRIMARY KEY,
                push_type TEXT NOT NULL,
                sent_at TEXT NOT NULL,
                detail TEXT DEFAULT ''
            );
            """
        )


def upsert_game(g: Dict[str, Any]) -> None:
    payload = {k: g.get(k) for k in (
        "game_id", "cba_schedule_id", "stage_tag", "home_abbr", "away_abbr",
        "home_team_en", "away_team_en", "home_team_cn", "away_team_cn",
        "home_conf", "away_conf", "home_record", "away_record",
        "kickoff_utc", "kickoff_bjt", "status", "home_score", "away_score",
        "linescores_json", "venue",
    )}
    payload["updated_at"] = now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO games (
                game_id, cba_schedule_id, stage_tag, home_abbr, away_abbr,
                home_team_en, away_team_en, home_team_cn, away_team_cn,
                home_conf, away_conf, home_record, away_record,
                kickoff_utc, kickoff_bjt, status, home_score, away_score,
                linescores_json, venue, updated_at
            ) VALUES (
                :game_id, :cba_schedule_id, :stage_tag, :home_abbr, :away_abbr,
                :home_team_en, :away_team_en, :home_team_cn, :away_team_cn,
                :home_conf, :away_conf, :home_record, :away_record,
                :kickoff_utc, :kickoff_bjt, :status, :home_score, :away_score,
                :linescores_json, :venue, :updated_at
            )
            ON CONFLICT(game_id) DO UPDATE SET
                stage_tag = excluded.stage_tag,
                home_abbr = excluded.home_abbr,
                away_abbr = excluded.away_abbr,
                home_team_en = excluded.home_team_en,
                away_team_en = excluded.away_team_en,
                home_team_cn = excluded.home_team_cn,
                away_team_cn = excluded.away_team_cn,
                home_conf = excluded.home_conf,
                away_conf = excluded.away_conf,
                kickoff_utc = excluded.kickoff_utc,
                kickoff_bjt = excluded.kickoff_bjt,
                home_record = COALESCE(NULLIF(excluded.home_record, ''), games.home_record),
                away_record = COALESCE(NULLIF(excluded.away_record, ''), games.away_record),
                status = excluded.status,
                home_score = COALESCE(excluded.home_score, games.home_score),
                away_score = COALESCE(excluded.away_score, games.away_score),
                venue = COALESCE(NULLIF(excluded.venue, ''), games.venue),
                updated_at = excluded.updated_at
            """,
            payload,
        )


def insert_odds_snapshot(
    game_id: str,
    source: str,
    home_ml: Optional[float],
    away_ml: Optional[float],
    spread_home: Optional[float],
    spread_home_odds: Optional[float],
    spread_away_odds: Optional[float],
    over_under_line: Optional[float],
    over_odds: Optional[float],
    under_odds: Optional[float],
) -> Optional[int]:
    if home_ml is None and spread_home is None and over_under_line is None:
        return None
    h_imp = a_imp = None
    if home_ml and away_ml and home_ml > 1.01 and away_ml > 1.01:
        h_imp, a_imp = power_devig_2way(home_ml, away_ml)

    with get_conn() as conn:
        last = conn.execute(
            """
            SELECT home_ml, away_ml, spread_home, spread_home_odds, spread_away_odds,
                   over_under_line, over_odds, under_odds
            FROM odds_snapshots WHERE game_id=? ORDER BY id DESC LIMIT 1
            """,
            (game_id,),
        ).fetchone()
        if last and (
            last["home_ml"] == home_ml
            and last["away_ml"] == away_ml
            and last["spread_home"] == spread_home
            and last["spread_home_odds"] == spread_home_odds
            and last["spread_away_odds"] == spread_away_odds
            and last["over_under_line"] == over_under_line
            and last["over_odds"] == over_odds
            and last["under_odds"] == under_odds
        ):
            return None
        cur = conn.execute(
            """
            INSERT INTO odds_snapshots (
                game_id, captured_at, source, home_ml, away_ml, home_implied, away_implied,
                spread_home, spread_home_odds, spread_away_odds, over_under_line, over_odds, under_odds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                game_id, now_iso(), source, home_ml, away_ml, h_imp, a_imp,
                spread_home, spread_home_odds, spread_away_odds, over_under_line, over_odds, under_odds,
            ),
        )
        return cur.lastrowid


def get_odds_history(game_id: str, before_utc: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if before_utc:
            rows = conn.execute(
                "SELECT * FROM odds_snapshots WHERE game_id = ? AND captured_at <= ? ORDER BY id ASC",
                (game_id, before_utc),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM odds_snapshots WHERE game_id = ? ORDER BY id ASC",
                (game_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_prematch_odds_snapshot(
    game_id: str,
    kickoff_utc: str,
    pred_created_at: Optional[str] = None,
    target_spread: Optional[float] = None,
    target_total: Optional[float] = None,
) -> Dict[str, Any]:
    with get_conn() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM odds_snapshots WHERE game_id = ? AND captured_at < ? ORDER BY id DESC",
                (game_id, kickoff_utc),
            ).fetchall()
        ]
    if not rows:
        return {}
    base = rows[0]
    if pred_created_at:
        before_pred = [r for r in rows if str(r.get("captured_at") or "") <= str(pred_created_at)]
        if before_pred:
            base = before_pred[0]
    out = dict(base)
    if target_spread is not None:
        for r in rows:
            if r.get("spread_home") is not None and abs(float(r["spread_home"]) - float(target_spread)) < 1e-6:
                if r.get("spread_home_odds") is not None:
                    out["spread_home_odds"] = r["spread_home_odds"]
                if r.get("spread_away_odds") is not None:
                    out["spread_away_odds"] = r["spread_away_odds"]
                break
    if target_total is not None:
        for r in rows:
            if r.get("over_under_line") is not None and abs(float(r["over_under_line"]) - float(target_total)) < 1e-6:
                if r.get("over_odds") is not None:
                    out["over_odds"] = r["over_odds"]
                if r.get("under_odds") is not None:
                    out["under_odds"] = r["under_odds"]
                break
    return out


def purge_invalid_games() -> int:
    valid_list = sorted(CBA_TEAMS.keys())
    ph = ",".join("?" for _ in valid_list)
    with get_conn() as conn:
        bad_rows = conn.execute(
            f"SELECT game_id FROM games WHERE home_abbr NOT IN ({ph}) OR away_abbr NOT IN ({ph}) OR home_abbr = away_abbr",
            valid_list + valid_list,
        ).fetchall()
        bad_ids = [r[0] for r in bad_rows]
        if not bad_ids:
            return 0
        bph = ",".join("?" for _ in bad_ids)
        conn.execute(f"DELETE FROM post_match_reviews WHERE game_id IN ({bph})", bad_ids)
        conn.execute(f"DELETE FROM predictions WHERE game_id IN ({bph})", bad_ids)
        conn.execute(f"DELETE FROM odds_snapshots WHERE game_id IN ({bph})", bad_ids)
        conn.execute(f"DELETE FROM games WHERE game_id IN ({bph})", bad_ids)
        return len(bad_ids)


def save_prediction(pred: Dict[str, Any]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                game_id, stage, is_locked, model_version, created_at,
                base_home_pts, base_away_pts, base_margin, base_total,
                fatigue_delta, injury_delta, manual_delta,
                final_home_pts, final_away_pts, final_margin, final_total,
                prob_home, prob_away, recommended_ml,
                spread_line, spread_pick, spread_prob, spread_edge,
                total_line, total_pick, total_prob, total_edge,
                margin_bands_json, market_prob_home, market_prob_away,
                traffic_light, traffic_note, odds_trend_note,
                confidence_score, confidence_tier,
                intel_items_json, fatigue_json, injuries_json, value_ev_json,
                summary_text, pushed_feishu
            ) VALUES (
                :game_id, :stage, :is_locked, :model_version, :created_at,
                :base_home_pts, :base_away_pts, :base_margin, :base_total,
                :fatigue_delta, :injury_delta, :manual_delta,
                :final_home_pts, :final_away_pts, :final_margin, :final_total,
                :prob_home, :prob_away, :recommended_ml,
                :spread_line, :spread_pick, :spread_prob, :spread_edge,
                :total_line, :total_pick, :total_prob, :total_edge,
                :margin_bands_json, :market_prob_home, :market_prob_away,
                :traffic_light, :traffic_note, :odds_trend_note,
                :confidence_score, :confidence_tier,
                :intel_items_json, :fatigue_json, :injuries_json, :value_ev_json,
                :summary_text, :pushed_feishu
            )
            """,
            pred,
        )
        return cur.lastrowid


def get_latest_prediction(game_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE game_id = ? ORDER BY is_locked DESC, id DESC LIMIT 1",
            (game_id,),
        ).fetchone()
        return dict(row) if row else None


def mark_feishu_pushed(pred_id: int) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE predictions SET pushed_feishu = 1 WHERE id = ?", (pred_id,))


def list_games_with_predictions(status: str = "ALL", limit: int = 120) -> List[Dict[str, Any]]:
    sql = """
        SELECT g.*,
               p.id AS prediction_id, p.stage AS pred_stage, p.is_locked AS pred_locked,
               p.final_home_pts, p.final_away_pts, p.final_margin, p.final_total,
               p.prob_home, p.prob_away, p.recommended_ml,
               p.spread_line, p.spread_pick, p.spread_prob, p.spread_edge,
               p.total_line, p.total_pick, p.total_prob, p.total_edge,
               p.traffic_light, p.traffic_note, p.confidence_score, p.confidence_tier
        FROM games g
        LEFT JOIN (
            SELECT p1.*
            FROM predictions p1
            WHERE p1.id = (
                SELECT p2.id FROM predictions p2
                WHERE p2.game_id = p1.game_id
                ORDER BY p2.is_locked DESC, p2.id DESC
                LIMIT 1
            )
        ) p ON g.game_id = p.game_id
        WHERE g.home_abbr != 'UNK' AND g.away_abbr != 'UNK' AND g.home_abbr != g.away_abbr
    """
    params: List[Any] = []
    if status == "SCHEDULED":
        sql += " AND g.status = 'SCHEDULED' AND g.kickoff_utc >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-6 hours')"
        sql += " ORDER BY g.kickoff_utc ASC LIMIT ?"
    elif status == "FINISHED":
        sql += " AND g.status = 'FINISHED' ORDER BY g.kickoff_utc DESC LIMIT ?"
    elif status == "LIVE":
        sql += " AND g.status = 'LIVE' ORDER BY g.kickoff_utc ASC LIMIT ?"
    else:
        sql += (
            " ORDER BY CASE WHEN g.status = 'LIVE' OR (g.status = 'SCHEDULED' AND g.kickoff_utc >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-6 hours')) THEN 0 ELSE 1 END ASC,"
            " CASE WHEN g.status IN ('LIVE', 'SCHEDULED') THEN g.kickoff_utc END ASC,"
            " g.kickoff_utc DESC LIMIT ?"
        )
    params.append(limit)
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def save_review(review: Dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO post_match_reviews (
                game_id, prediction_id, reviewed_at,
                actual_home_score, actual_away_score, actual_margin, actual_total,
                ml_hit, spread_hit, total_hit, band_top2_hit,
                brier_score, margin_abs_err, total_abs_err,
                ml_odds, ml_profit, spread_profit, total_profit,
                confidence_score, attribution_type, root_cause_analysis, tuning_suggestion
            ) VALUES (
                :game_id, :prediction_id, :reviewed_at,
                :actual_home_score, :actual_away_score, :actual_margin, :actual_total,
                :ml_hit, :spread_hit, :total_hit, :band_top2_hit,
                :brier_score, :margin_abs_err, :total_abs_err,
                :ml_odds, :ml_profit, :spread_profit, :total_profit,
                :confidence_score, :attribution_type, :root_cause_analysis, :tuning_suggestion
            )
            ON CONFLICT(game_id) DO UPDATE SET
                prediction_id = excluded.prediction_id,
                reviewed_at = excluded.reviewed_at,
                actual_home_score = excluded.actual_home_score,
                actual_away_score = excluded.actual_away_score,
                actual_margin = excluded.actual_margin,
                actual_total = excluded.actual_total,
                ml_hit = excluded.ml_hit,
                spread_hit = excluded.spread_hit,
                total_hit = excluded.total_hit,
                band_top2_hit = excluded.band_top2_hit,
                brier_score = excluded.brier_score,
                margin_abs_err = excluded.margin_abs_err,
                total_abs_err = excluded.total_abs_err,
                ml_odds = excluded.ml_odds,
                ml_profit = excluded.ml_profit,
                spread_profit = excluded.spread_profit,
                total_profit = excluded.total_profit,
                confidence_score = excluded.confidence_score,
                attribution_type = excluded.attribution_type,
                root_cause_analysis = excluded.root_cause_analysis,
                tuning_suggestion = excluded.tuning_suggestion
            """,
            review,
        )


def list_reviews(limit: int = 5000) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT r.*, g.stage_tag, g.home_abbr, g.away_abbr, g.home_team_cn, g.away_team_cn,
                   g.home_conf, g.away_conf, g.kickoff_bjt,
                   p.recommended_ml, p.prob_home, p.prob_away,
                   p.final_home_pts, p.final_away_pts, p.final_margin, p.final_total,
                   p.spread_line, p.spread_pick, p.spread_prob, p.spread_edge,
                   p.total_line, p.total_pick, p.total_prob, p.total_edge,
                   p.margin_bands_json, p.traffic_light, p.traffic_note, p.stage, p.is_locked
            FROM post_match_reviews r
            JOIN games g ON r.game_id = g.game_id
            JOIN predictions p ON r.prediction_id = p.id
            ORDER BY substr(g.kickoff_bjt, 1, 10) DESC, r.confidence_score DESC, g.kickoff_bjt ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_parlay_snapshot(
    match_day: str,
    parlay_name: str,
    parlay_kind: str,
    legs: List[Dict[str, Any]],
    combined_odds: Optional[float],
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO parlay_snapshots (
                match_day, parlay_name, parlay_kind, legs_json, combined_odds, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (match_day, parlay_name, parlay_kind, json.dumps(legs, ensure_ascii=False), combined_odds, now_iso()),
        )


def list_parlay_snapshots() -> Dict[str, List[Dict[str, Any]]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM parlay_snapshots ORDER BY match_day DESC, id ASC").fetchall()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        d = dict(r)
        try:
            d["legs"] = json.loads(d.get("legs_json") or "[]")
        except Exception:
            d["legs"] = []
        out.setdefault(d["match_day"], []).append(d)
    return out


def save_backtest_run(run: Dict[str, Any]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO backtest_runs (
                created_at, date_from, date_to, total_games,
                ml_accuracy, brier_score, margin_mae, total_mae, details_json
            ) VALUES (
                :created_at, :date_from, :date_to, :total_games,
                :ml_accuracy, :brier_score, :margin_mae, :total_mae, :details_json
            )
            """,
            run,
        )
        return cur.lastrowid


def get_latest_backtest() -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM backtest_runs ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None


def has_auto_pushed(push_key: str) -> bool:
    with get_conn() as conn:
        return conn.execute("SELECT 1 FROM auto_push_logs WHERE push_key = ?", (push_key,)).fetchone() is not None


def mark_auto_pushed(push_key: str, push_type: str, detail: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO auto_push_logs (push_key, push_type, sent_at, detail) VALUES (?, ?, ?, ?)",
            (push_key, push_type, now_iso(), detail),
        )


def prune_redundant_predictions(keep_days: int = 7) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            DELETE FROM predictions
            WHERE is_locked = 0
              AND game_id IN (
                  SELECT game_id FROM games
                  WHERE status = 'FINISHED'
                    AND kickoff_utc < strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)
              )
              AND id NOT IN (SELECT prediction_id FROM post_match_reviews WHERE prediction_id IS NOT NULL)
              AND id NOT IN (SELECT MAX(id) FROM predictions GROUP BY game_id)
            """,
            (f"-{int(keep_days)} days",),
        )
        return int(cur.rowcount or 0)
