"""
CBA 手机+桌面双端云端静态站生成器（GitHub Pages 0 成本自动发布）
- 顶部内置 ⚽ 足球量化 ⇄ 🏀 NBA 量化 ⇄ 🐉 CBA 量化 三站一键互切导航
- 完整对齐 NBA v1.5 全部核心标准：让分/大小分 C 位主推、剔除 <1.35 蚊子肉、盘口锚定校准透明展示、全链路 客:主 统一、四维复盘与 14 天公证期横幅
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from config import (
    AUDIT_END_DATE,
    AUDIT_START_DATE,
    CBA_SITE_URL,
    DOCS_DIR,
    FOOTBALL_SITE_URL,
    MODEL_VERSION,
    NBA_SITE_URL,
)
from database import (
    get_conn,
    get_latest_backtest,
    get_latest_prediction,
    get_odds_history,
    init_db,
    list_games_with_predictions,
    list_reviews,
    save_parlay_snapshot,
)
from engine.cba_predictor import compute_cba_confidence
from engine.cba_review import summarize_cba_reviews
from engine.gpt_intel_officer import refresh_cba_gpt_intel

BJT = timezone(timedelta(hours=8))


def _j(raw: Any, default: Any) -> Any:
    if not raw:
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


def _lock_upcoming_cba_parlays(games_out: List[Dict[str, Any]]) -> None:
    now_utc = datetime.now(timezone.utc)
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for g in games_out:
        if g.get("status") != "SCHEDULED" or not g.get("prediction"):
            continue
        try:
            kdt = datetime.fromisoformat(str(g["kickoff_utc"]).replace("Z", "+00:00"))
        except Exception:
            continue
        hrs = (kdt - now_utc).total_seconds() / 3600.0
        if 0.2 <= hrs <= 24.0:
            day = str(g.get("kickoff_bjt") or "")[:10]
            if day:
                by_day.setdefault(day, []).append(g)

    for day, items in by_day.items():
        cands = []
        for g in items:
            p = g["prediction"]
            c = p.get("confidence") or {}
            if p.get("traffic_light") == "RED":
                continue
            oh = g.get("odds_history") or []
            last_od = oh[-1] if oh else {}
            rec = p.get("recommended_ml")
            ml_odd = last_od.get("home_ml") if rec == "H" else last_od.get("away_ml")
            ml_label = f"{g['home_team_cn']}胜" if rec == "H" else f"{g['away_team_cn']}胜"
            sp_odd = last_od.get("spread_home_odds") if p.get("spread_pick") == "HOME_COVER" else last_od.get("spread_away_odds")
            sp_label = None
            if p.get("spread_line") is not None and p.get("spread_pick"):
                sp_label = (
                    f"{g['home_team_cn']}{p['spread_line']:+.1f}"
                    if p["spread_pick"] == "HOME_COVER"
                    else f"{g['away_team_cn']}{-p['spread_line']:+.1f}"
                )
            ou_odd = last_od.get("over_odds") if p.get("total_pick") == "OVER" else last_od.get("under_odds")
            ou_label = None
            if p.get("total_line") is not None and p.get("total_pick"):
                ou_label = f"大分(>{p['total_line']:.1f})" if p["total_pick"] == "OVER" else f"小分(<{p['total_line']:.1f})"

            cands.append(
                {
                    "g": g, "p": p, "c": c,
                    "sc": float(c.get("score") or 0),
                    "light": p.get("traffic_light"),
                    "margin_abs": abs(float(p.get("final_margin") or 0)),
                    "ml_odd": float(ml_odd) if ml_odd else None,
                    "ml_code": rec, "ml_label": ml_label,
                    "sp_odd": float(sp_odd) if sp_odd else None,
                    "sp_code": p.get("spread_pick"), "sp_line": p.get("spread_line"),
                    "sp_label": sp_label, "sp_edge": float(p.get("spread_edge") or 0),
                    "ou_odd": float(ou_odd) if ou_odd else None,
                    "ou_code": p.get("total_pick"), "ou_line": p.get("total_line"),
                    "ou_label": ou_label, "ou_edge": float(p.get("total_edge") or 0),
                }
            )

        sp_pool = [x for x in cands if x["sp_label"] and x["sp_odd"] and x["c"].get("is_spread_play")]
        sp_pool.sort(key=lambda x: x["sp_edge"], reverse=True)
        if len(sp_pool) >= 2:
            legs = sp_pool[:2]
            comb = round(legs[0]["sp_odd"] * legs[1]["sp_odd"], 2)
            save_parlay_snapshot(
                day, "让分精选 2串1", "spread",
                [
                    {
                        "game_id": x["g"]["game_id"],
                        "match": f"{x['g']['away_team_cn']}@{x['g']['home_team_cn']}",
                        "pick_code": x["sp_code"], "line": x["sp_line"],
                        "pick_odds": round(x["sp_odd"], 3),
                        "pick_label": f"{x['sp_label']} @{x['sp_odd']:.2f}",
                        "conf": round(x["sc"], 1),
                    }
                    for x in legs
                ],
                comb,
            )

        ou_pool = [x for x in cands if x["ou_label"] and x["ou_odd"] and x["ou_edge"] >= 2.5]
        ou_pool.sort(key=lambda x: x["ou_edge"], reverse=True)
        if len(ou_pool) >= 2:
            legs = ou_pool[:2]
            comb = round(legs[0]["ou_odd"] * legs[1]["ou_odd"], 2)
            save_parlay_snapshot(
                day, "大小分精选 2串1", "total",
                [
                    {
                        "game_id": x["g"]["game_id"],
                        "match": f"{x['g']['away_team_cn']}@{x['g']['home_team_cn']}",
                        "pick_code": x["ou_code"], "line": x["ou_line"],
                        "pick_odds": round(x["ou_odd"], 3),
                        "pick_label": f"{x['ou_label']} @{x['ou_odd']:.2f}",
                        "conf": round(x["sc"], 1),
                    }
                    for x in legs
                ],
                comb,
            )

        bankers = [
            x for x in cands
            if x["light"] == "GREEN" and x["sc"] >= 68.0 and x["margin_abs"] >= 4.5
            and x["ml_odd"] and 1.35 <= x["ml_odd"] <= 1.80
        ]
        bankers.sort(key=lambda x: x["sc"], reverse=True)
        if len(bankers) >= 2:
            legs = bankers[:2]
            comb = round(legs[0]["ml_odd"] * legs[1]["ml_odd"], 2)
            save_parlay_snapshot(
                day, "价值胜负 2串1", "ml",
                [
                    {
                        "game_id": x["g"]["game_id"],
                        "match": f"{x['g']['away_team_cn']}@{x['g']['home_team_cn']}",
                        "pick_code": x["ml_code"], "line": None,
                        "pick_odds": round(x["ml_odd"], 3),
                        "pick_label": f"{x['ml_label']} @{x['ml_odd']:.2f}",
                        "conf": round(x["sc"], 1),
                    }
                    for x in legs
                ],
                comb,
            )


def export_static_site() -> Dict[str, Any]:
    init_db()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    with get_conn() as conn:
        upcoming = conn.execute(
            "SELECT COUNT(*) FROM games WHERE status='SCHEDULED' AND kickoff_utc >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-6 hours')"
        ).fetchone()[0]
        locked = conn.execute("SELECT COUNT(DISTINCT game_id) FROM predictions WHERE is_locked=1").fetchone()[0]
        snaps = conn.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0]

    live_rows = list_games_with_predictions(status="LIVE", limit=40)
    sched_rows = list_games_with_predictions(status="SCHEDULED", limit=120)
    fin_rows = list_games_with_predictions(status="FINISHED", limit=45)
    seen = set()
    raw_games = []
    for g in live_rows + sched_rows + fin_rows:
        if g["game_id"] not in seen:
            seen.add(g["game_id"])
            raw_games.append(g)

    games_out = []
    for g in raw_games:
        gid = g["game_id"]
        pred = get_latest_prediction(gid)
        odds_hist = get_odds_history(gid)
        pred_clean = None
        if pred:
            last_od = odds_hist[-1] if odds_hist else {}
            rec_ml_od = last_od.get("home_ml") if pred.get("recommended_ml") == "H" else last_od.get("away_ml")
            conf = compute_cba_confidence(pred, rec_ml_odds=rec_ml_od)
            try:
                created_bjt = (
                    datetime.fromisoformat(str(pred["created_at"]).replace("Z", "+00:00"))
                    .astimezone(BJT)
                    .strftime("%m-%d %H:%M")
                )
            except Exception:
                created_bjt = str(pred.get("created_at") or "")[:16]
            pred_clean = {
                "id": pred["id"],
                "stage": pred["stage"],
                "is_locked": bool(pred["is_locked"]),
                "created_at": pred["created_at"],
                "created_bjt": created_bjt,
                "base_home_pts": pred["base_home_pts"],
                "base_away_pts": pred["base_away_pts"],
                "fatigue_delta": pred["fatigue_delta"],
                "injury_delta": pred["injury_delta"],
                "final_home_pts": pred["final_home_pts"],
                "final_away_pts": pred["final_away_pts"],
                "final_margin": pred["final_margin"],
                "final_total": pred["final_total"],
                "prob_home": pred["prob_home"],
                "prob_away": pred["prob_away"],
                "recommended_ml": pred["recommended_ml"],
                "spread_line": pred["spread_line"],
                "spread_pick": pred["spread_pick"],
                "spread_prob": pred["spread_prob"],
                "spread_edge": pred["spread_edge"],
                "total_line": pred["total_line"],
                "total_pick": pred["total_pick"],
                "total_prob": pred["total_prob"],
                "total_edge": pred["total_edge"],
                "margin_bands": _j(pred.get("margin_bands_json"), []),
                "market_prob_home": pred["market_prob_home"],
                "market_prob_away": pred["market_prob_away"],
                "traffic_light": pred["traffic_light"],
                "traffic_note": pred["traffic_note"],
                "odds_trend_note": pred["odds_trend_note"],
                "confidence": conf,
                "intel_items": _j(pred.get("intel_items_json"), []),
                "fatigue": _j(pred.get("fatigue_json"), {}),
                "injuries": _j(pred.get("injuries_json"), {}),
                "value_ev": _j(pred.get("value_ev_json"), {}),
            }

        trimmed_odds = odds_hist[-12:]
        games_out.append(
            {
                "game_id": gid,
                "stage_tag": g.get("stage_tag") or "常规赛",
                "home_abbr": g["home_abbr"],
                "away_abbr": g["away_abbr"],
                "home_team_cn": g["home_team_cn"],
                "away_team_cn": g["away_team_cn"],
                "home_conf": g.get("home_conf") or "NORTH",
                "away_conf": g.get("away_conf") or "NORTH",
                "home_record": g.get("home_record") or "",
                "away_record": g.get("away_record") or "",
                "kickoff_bjt": g["kickoff_bjt"],
                "kickoff_utc": g["kickoff_utc"],
                "status": g["status"],
                "home_score": g["home_score"],
                "away_score": g["away_score"],
                "venue": g.get("venue") or "",
                "prediction": pred_clean,
                "odds_history": [
                    {
                        "captured_at": o["captured_at"],
                        "home_ml": o["home_ml"],
                        "away_ml": o["away_ml"],
                        "home_implied": o["home_implied"],
                        "spread_home": o["spread_home"],
                        "spread_home_odds": o["spread_home_odds"],
                        "spread_away_odds": o["spread_away_odds"],
                        "over_under_line": o["over_under_line"],
                        "over_odds": o["over_odds"],
                        "under_odds": o["under_odds"],
                    }
                    for o in trimmed_odds
                ],
            }
        )

    _lock_upcoming_cba_parlays(games_out)

    try:
        gpt_cache = refresh_cba_gpt_intel(games_out, max_games=8)
    except Exception:
        gpt_cache = {}
    for g in games_out:
        g["gpt_intel"] = gpt_cache.get(g["game_id"])

    reviews = list_reviews(limit=5000)
    for r in reviews:
        r["margin_bands"] = _j(r.get("margin_bands_json"), [])
        r.pop("margin_bands_json", None)
    rev_summary = summarize_cba_reviews(reviews)

    bt = get_latest_backtest()
    if bt:
        bt["details"] = _j(bt.get("details_json"), {})
        bt.pop("details_json", None)

    updated_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M")
    payload = {
        "updated_bjt": updated_bjt,
        "model_version": MODEL_VERSION,
        "audit_start_date": AUDIT_START_DATE,
        "audit_end_date": AUDIT_END_DATE,
        "links": {"football": FOOTBALL_SITE_URL, "nba": NBA_SITE_URL, "cba": CBA_SITE_URL},
        "overview": {"upcoming_games": upcoming, "locked_predictions": locked, "odds_snapshots": snaps},
        "games": games_out,
        "reviews": {"summary": rev_summary, "items": reviews},
        "backtest": bt,
    }

    (DOCS_DIR / "data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    html_out = (
        CBA_HTML
        .replace("__FOOTBALL_URL__", FOOTBALL_SITE_URL)
        .replace("__NBA_URL__", NBA_SITE_URL)
    )
    (DOCS_DIR / "index.html").write_text(html_out, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    return {"ok": True, "updated_bjt": updated_bjt, "games_exported": len(games_out), "reviews_exported": len(reviews)}


CBA_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>🐉 CBA 篮球量化情报官 · 让分 / 大小分 / 独赢 / 胜分差</title>
  <style>
    :root {
      --bg:#0b0f17; --card:#141b29; --card2:#1b2436; --border:#27344d;
      --text:#f1f5f9; --muted:#94a3b8; --accent:#e11d48; --gold:#facc15;
      --green:#22c55e; --yellow:#f59e0b; --red:#ef4444; --blue:#38bdf8;
    }
    * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }
    header { position:sticky; top:0; z-index:40; background:rgba(11,15,23,.94); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); padding:10px 14px; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
    .brand { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
    .brand h1 { margin:0; font-size:17px; background:linear-gradient(90deg,#fb7185,#facc15); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
    .switch-bar { display:inline-flex; background:#0f172a; border:1px solid var(--border); border-radius:999px; padding:2px; gap:2px; }
    .switch-btn { text-decoration:none; font-size:12px; font-weight:700; padding:4px 10px; border-radius:999px; color:var(--muted); transition:.15s; }
    .switch-btn:hover { color:#fff; }
    .switch-btn.active { background:linear-gradient(135deg,#be123c,#e11d48); color:#fff; box-shadow:0 0 10px rgba(225,29,72,.45); }
    .sync-tag { font-size:11px; color:var(--muted); }
    .wrap { max-width:1120px; margin:0 auto; padding:12px 12px 48px; }
    .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-bottom:12px; }
    @media(max-width:720px){ .kpis { grid-template-columns:repeat(2,1fr); } }
    .kpi { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px 12px; }
    .kpi-lbl { font-size:11px; color:var(--muted); }
    .kpi-val { font-size:21px; font-weight:800; margin-top:2px; }
    .kpi-sub { font-size:11px; color:var(--blue); margin-top:2px; }
    .tabs { display:flex; gap:6px; margin-bottom:12px; overflow-x:auto; }
    .tab { padding:8px 14px; border-radius:10px; border:1px solid var(--border); background:var(--card); color:var(--muted); font-size:13px; font-weight:700; cursor:pointer; white-space:nowrap; }
    .tab.active { background:linear-gradient(135deg,#be123c,#e11d48); color:#fff; border-color:transparent; }
    .sec { display:none; }
    .sec.active { display:block; }
    .bar { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; align-items:center; }
    .chip { padding:5px 11px; border-radius:999px; border:1px solid var(--border); background:var(--card); color:var(--muted); font-size:12px; font-weight:600; cursor:pointer; }
    .chip.active { background:#1e293b; color:#fff; border-color:var(--accent); }
    .parlay-wrap { background:linear-gradient(135deg,rgba(225,29,72,.12),rgba(15,23,42,.92)); border:1px solid rgba(225,29,72,.42); border-radius:13px; padding:12px; margin-bottom:14px; }
    .parlay-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(265px,1fr)); gap:10px; margin-top:8px; }
    .parlay-card { background:rgba(15,23,42,.88); border:1px solid var(--border); border-radius:10px; padding:10px; }
    .parlay-leg { display:flex; justify-content:space-between; align-items:center; gap:6px; font-size:12px; padding:5px 7px; border-radius:7px; background:#0b1220; margin-top:5px; cursor:pointer; }
    .cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(330px,1fr)); gap:10px; }
    .card { background:var(--card); border:1px solid var(--border); border-left:4px solid var(--accent); border-radius:13px; padding:12px; cursor:pointer; transition:.15s; }
    .card:hover { border-color:var(--accent); transform:translateY(-1px); }
    .card.light-GREEN { border-left-color:var(--green); }
    .card.light-YELLOW { border-left-color:var(--yellow); }
    .card.light-RED { border-left-color:var(--red); opacity:.92; }
    .badge { display:inline-flex; align-items:center; gap:3px; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }
    .b-north { background:linear-gradient(135deg,#1d4ed8,#2563eb); color:#fff; }
    .b-south { background:linear-gradient(135deg,#be123c,#e11d48); color:#fff; }
    .b-green { background:rgba(34,197,94,.16); color:#4ade80; border:1px solid rgba(34,197,94,.45); }
    .b-yellow { background:rgba(245,158,11,.16); color:#fbbf24; border:1px solid rgba(245,158,11,.45); }
    .b-red { background:rgba(239,68,68,.18); color:#f87171; border:1px solid rgba(239,68,68,.5); }
    .b-gold { background:rgba(250,204,21,.16); color:#fde047; border:1px solid rgba(250,204,21,.5); }
    .b-muted { background:#0f172a; color:var(--muted); border:1px solid var(--border); }
    .matchup { display:flex; justify-content:space-between; align-items:center; gap:6px; margin:8px 0 6px; font-size:16px; font-weight:800; }
    .score-pill { background:#0b1220; border:1px solid var(--border); padding:3px 10px; border-radius:9px; font-size:14px; color:var(--gold); white-space:nowrap; }
    .prob-bar { display:flex; height:7px; border-radius:999px; overflow:hidden; background:#0b1220; margin:6px 0 4px; }
    .pb-a { background:#38bdf8; } .pb-h { background:#fb7185; }
    .tri-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:8px; }
    .tri-box { background:#0d1422; border:1px solid var(--border); border-radius:8px; padding:6px 7px; font-size:11px; }
    .tri-box strong { display:block; font-size:12px; margin-top:2px; color:#fff; }
    .tri-box.elite { border-color:rgba(250,204,21,.65); background:rgba(250,204,21,.08); }
    .pill-row { display:flex; gap:5px; flex-wrap:wrap; margin-top:7px; align-items:center; }
    .box { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:10px; }
    .box h4 { margin:0 0 8px; font-size:14px; color:var(--gold); }
    table { width:100%; border-collapse:collapse; font-size:12px; }
    th,td { padding:7px 8px; border-bottom:1px solid var(--border); text-align:left; }
    th { color:var(--muted); font-weight:600; }
    .modal { position:fixed; inset:0; background:rgba(0,0,0,.72); display:none; justify-content:center; align-items:flex-end; z-index:99; }
    .modal.open { display:flex; }
    .sheet { width:100%; max-width:680px; max-height:88vh; overflow-y:auto; background:var(--bg); border-top:2px solid var(--accent); border-radius:16px 16px 0 0; padding:14px; }
    .btn { padding:6px 12px; border-radius:8px; border:1px solid var(--border); background:var(--card2); color:#fff; font-size:12px; font-weight:700; cursor:pointer; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="switch-bar">
        <a class="switch-btn" href="__FOOTBALL_URL__">⚽ 足球量化</a>
        <a class="switch-btn" href="__NBA_URL__">🏀 NBA 量化</a>
        <span class="switch-btn active">🐉 CBA 量化</span>
      </div>
      <h1>CBA 篮球量化情报官</h1>
    </div>
    <div class="sync-tag" id="syncTime">同步中...</div>
  </header>

  <div class="wrap">
    <div class="kpis" id="kpiGrid"></div>
    <div class="tabs">
      <button class="tab active" onclick="goTab('games', this)">🐉 今日焦点与配串</button>
      <button class="tab" onclick="goTab('reviews', this)">📋 四维赛后复盘</button>
      <button class="tab" onclick="goTab('backtest', this)">🧪 历史无作弊回测</button>
    </div>

    <div id="sec-games" class="sec active">
      <div class="box" style="padding:8px 11px;font-size:11px;color:var(--muted);margin-bottom:10px;line-height:1.6;">
        <div><strong style="color:#e2e8f0;">📖 一眼看懂（CBA v1.7 强锚定 Kambi·严控精选）：</strong><span style="color:#4ade80;font-weight:700;">🟢绿灯</span>=与 Kambi 盘口共识且走势平稳 ｜ <span style="color:#fbbf24;font-weight:700;">🟡黄灯</span>=待开盘或轻度分歧 ｜ <span style="color:#f87171;font-weight:700;">🔴红灯</span>=跳盘异动/看法打架(严防外援变阵，建议跳过)</div>
        <div><strong style="color:#fde047;">🟨 金黄亮框 = 核心主推位：</strong>优先看 <strong style="color:#7dd3fc;">① 💎让分精选</strong>（同向≥2.0分/反向受让≥2.6分，禁≥15分深盘受让）与 <strong style="color:#fb923c;">② 🔥大小分精选</strong>（≥2.5分）；<strong style="color:#f87171;">独赢 &lt; 1.35 蚊子肉严禁单买</strong>。另：CBA 联盟无官方伤病单，已启用临场跳盘熔断 + GPT 外援风控。</div>
      </div>
      <div class="bar" id="filterBar">
        <button class="chip active" data-st="SCHEDULED" onclick="setStatus('SCHEDULED', this)">即将开赛</button>
        <button class="chip" data-st="FINISHED" onclick="setStatus('FINISHED', this)">近期完场</button>
        <button class="chip" data-st="ALL" onclick="setStatus('ALL', this)">全部场次</button>
        <span style="color:var(--border);">|</span>
        <button class="chip active" data-pl="ALL" onclick="setPool('ALL', this)">全部池</button>
        <button class="chip" data-pl="SPREAD" onclick="setPool('SPREAD', this)">💎 让分精选</button>
        <button class="chip" data-pl="TOTAL" onclick="setPool('TOTAL', this)">🔥 大小分精选</button>
        <button class="chip" data-pl="BANKER" onclick="setPool('BANKER', this)">🛡️ 价值独赢(≥1.35)</button>
      </div>
      <div id="parlayWrap"></div>
      <div class="cards" id="gamesGrid"></div>
    </div>

    <div id="sec-reviews" class="sec"><div id="revWrap"></div></div>
    <div id="sec-backtest" class="sec"><div id="btWrap"></div></div>
  </div>

  <div class="modal" id="modal" onclick="if(event.target===this) closeSheet()">
    <div class="sheet" id="sheet"></div>
  </div>

  <script>
    let DATA = null;
    let curStatus = 'SCHEDULED';
    let curPool = 'ALL';

    function goTab(name, btn) {
      document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.sec').forEach(s => s.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('sec-' + name).classList.add('active');
    }
    function setStatus(st, btn) {
      curStatus = st;
      document.querySelectorAll('[data-st]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderGames();
    }
    function setPool(pl, btn) {
      curPool = pl;
      document.querySelectorAll('[data-pl]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderGames();
    }
    function closeSheet() { document.getElementById('modal').classList.remove('open'); }

    function confBadge(conf) {
      return conf === 'NORTH' ? '<span class="badge b-north">北</span>' : '<span class="badge b-south">南</span>';
    }
    function lightBadge(lt) {
      if (lt === 'GREEN') return '<span class="badge b-green">🟢 绿灯共识</span>';
      if (lt === 'RED') return '<span class="badge b-red">🔴 高危跳过</span>';
      return '<span class="badge b-yellow">🟡 轻度分歧</span>';
    }
    function latestOdds(g) {
      const h = g.odds_history || [];
      return h.length ? h[h.length - 1] : {};
    }
    function formatProjScore(awayPts, homePts, recMl) {
      const fa = Number(awayPts) || 0;
      const fh = Number(homePts) || 0;
      let a = Math.round(fa);
      let h = Math.round(fh);
      if (a === h) {
        const rawSum = fa + fh;
        if (recMl === 'A') {
          if (Math.abs((a + h - 1) - rawSum) <= Math.abs((a + h + 1) - rawSum)) h -= 1;
          else a += 1;
        } else {
          if (Math.abs((a + h - 1) - rawSum) <= Math.abs((a + h + 1) - rawSum)) a -= 1;
          else h += 1;
        }
      }
      return `${a}:${h}`;
    }

    async function boot() {
      const r = await fetch('./data.json?t=' + Date.now());
      DATA = await r.json();
      document.getElementById('syncTime').textContent = '更新于 北京时间 ' + (DATA.updated_bjt || '-');
      renderKpis();
      renderGames();
      renderReviews();
      renderBacktest();
    }

    function renderKpis() {
      const ov = DATA.overview || {};
      const rs = (DATA.reviews && DATA.reviews.summary) || {};
      const bt = DATA.backtest || {};
      const btTiers = (bt.details && bt.details.tier_summaries) || [];
      const strong = btTiers.filter(t => !t.tier.includes('五五开'));
      const stHits = strong.reduce((s, x) => s + x.hits, 0);
      const stTot = strong.reduce((s, x) => s + x.total, 0);
      const spProf = rs.spread_profit;
      const ouProf = rs.total_ou_profit;
      const mlProf = rs.ml_profit;
      document.getElementById('kpiGrid').innerHTML = `
        <div class="kpi"><div class="kpi-lbl">即将开赛 CBA</div><div class="kpi-val">${ov.upcoming_games ?? 0} 场</div><div class="kpi-sub">已锁盘 ${ov.locked_predictions ?? 0} 场 · Kambi快照 ${ov.odds_snapshots ?? 0} 条</div></div>
        <div class="kpi"><div class="kpi-lbl">实盘让分(ATS) · 主战绩</div><div class="kpi-val" style="color:#4ade80;">${rs.spread_total ? (rs.spread_acc*100).toFixed(1)+'%' : '公证启跑'}</div><div class="kpi-sub">${rs.spread_total ? `让分 ${rs.spread_hits}/${rs.spread_total} · 大小 ${rs.total_ou_acc!=null?(rs.total_ou_acc*100).toFixed(0)+'%':'-'} · 独赢 ${(rs.ml_acc*100).toFixed(0)}%` : `自 ${DATA.audit_start_date} 起锁单公证`}</div></div>
        <div class="kpi"><div class="kpi-lbl">让分均注100元（主推）</div><div class="kpi-val" style="color:${(spProf||0)>=0?'#4ade80':'#f87171'};">${spProf!=null ? `${spProf>=0?'+':''}${spProf}元` : '待首日结算'}</div><div class="kpi-sub">${spProf!=null ? `ROI ${rs.spread_roi>=0?'+':''}${rs.spread_roi}% · 大小 ${ouProf!=null?(ouProf>=0?'+':'')+ouProf:'-'} · 独赢 ${mlProf!=null?(mlProf>=0?'+':'')+mlProf:'-'}` : '今晚 22:30 自动四维结算'}</div></div>
        <div class="kpi"><div class="kpi-lbl">本赛季无作弊回测</div><div class="kpi-val" style="color:#facc15;">${bt.ml_accuracy ? (bt.ml_accuracy*100).toFixed(1)+'%' : '-'}</div><div class="kpi-sub">${bt.total_games||0}场 · 主攻档 ${stTot ? (stHits/stTot*100).toFixed(1)+'%' : '-'}</div></div>
      `;
    }

    function renderParlays(list) {
      const wrap = document.getElementById('parlayWrap');
      if (curStatus !== 'SCHEDULED') { wrap.innerHTML = ''; return; }
      const nowMs = Date.now();
      const schedOnly = list.filter(g => {
        if (g.status !== 'SCHEDULED' || !g.prediction || g.prediction.traffic_light === 'RED') return false;
        const t = Date.parse(g.kickoff_utc || '');
        if (!isNaN(t) && (t - nowMs < 5 * 60 * 1000 || t - nowMs > 30 * 3600 * 1000)) return false;
        return true;
      });
      const days = [...new Set(schedOnly.map(g => (g.kickoff_bjt || '').slice(0, 10)).filter(Boolean))].sort();
      const targetDay = days[0] || '';
      const dayGames = targetDay ? schedOnly.filter(g => (g.kickoff_bjt || '').slice(0, 10) === targetDay) : [];
      const cands = dayGames.map(g => {
        const p = g.prediction, c = p.confidence || {}, od = latestOdds(g);
        const rec = p.recommended_ml;
        const mlOdd = rec === 'H' ? od.home_ml : od.away_ml;
        const mlLbl = (rec === 'H' ? g.home_team_cn : g.away_team_cn) + '胜';
        const spLbl = p.spread_line != null && p.spread_pick
          ? (p.spread_pick === 'HOME_COVER' ? `${g.home_team_cn}${p.spread_line>0?'+':''}${p.spread_line}` : `${g.away_team_cn}${-p.spread_line>0?'+':''}${-p.spread_line}`)
          : null;
        const spOdd = (p.spread_pick === 'HOME_COVER' ? od.spread_home_odds : od.spread_away_odds) || null;
        const ouLbl = p.total_line != null && p.total_pick
          ? (p.total_pick === 'OVER' ? `大分(>${p.total_line})` : `小分(<${p.total_line})`)
          : null;
        const ouOdd = (p.total_pick === 'OVER' ? od.over_odds : od.under_odds) || null;
        return { g, p, c, sc: c.score || 0, light: p.traffic_light, mAbs: Math.abs(p.final_margin || 0), mlOdd, mlLbl, spLbl, spOdd, spEdge: p.spread_edge || 0, ouLbl, ouOdd, ouEdge: p.total_edge || 0 };
      });

      const bankers = cands.filter(x => x.light === 'GREEN' && x.sc >= 68 && x.mAbs >= 4.5 && x.mlOdd >= 1.35 && x.mlOdd <= 1.80).sort((a,b) => b.sc - a.sc);
      const spElites = cands.filter(x => x.spLbl && x.spOdd && x.c.is_spread_play).sort((a,b) => b.spEdge - a.spEdge);
      const ouElites = cands.filter(x => x.ouLbl && x.ouOdd && x.c.is_total_play).sort((a,b) => b.ouEdge - a.ouEdge);

      const cards = [];
      if (spElites.length >= 2) {
        const legs = spElites.slice(0,2);
        const comb = (legs[0].spOdd * legs[1].spOdd).toFixed(2);
        cards.push(`<div class="parlay-card" style="border-color:rgba(250,204,21,.55);"><div style="display:flex;justify-content:space-between;"><strong>💎 让分精选 2串1（主推）</strong><span class="badge b-gold">${comb}倍</span></div>${legs.map(x=>`<div class="parlay-leg" onclick="openSheet('${x.g.game_id}')"><span>${x.g.away_team_cn}@${x.g.home_team_cn} (优势+${x.spEdge.toFixed(1)}分)</span><strong>${x.spLbl} @${x.spOdd.toFixed(2)}</strong></div>`).join('')}</div>`);
      } else {
        cards.push(`<div class="parlay-card"><strong>💎 让分精选 2串1（宁缺毋滥）</strong><div style="font-size:12px;color:var(--muted);margin-top:6px;">当前让分高优势场次 ${spElites.length} 场（需 ≥2 场且优势 ≥2.0 分），暂不硬凑。</div></div>`);
      }
      if (ouElites.length >= 2) {
        const legs = ouElites.slice(0,2);
        const comb = (legs[0].ouOdd * legs[1].ouOdd).toFixed(2);
        cards.push(`<div class="parlay-card" style="border-color:rgba(251,146,60,.55);"><div style="display:flex;justify-content:space-between;"><strong>🔥 大小分精选 2串1</strong><span class="badge b-gold">${comb}倍</span></div>${legs.map(x=>`<div class="parlay-leg" onclick="openSheet('${x.g.game_id}')"><span>${x.g.away_team_cn}@${x.g.home_team_cn} (优势+${x.ouEdge.toFixed(1)}分)</span><strong>${x.ouLbl} @${x.ouOdd.toFixed(2)}</strong></div>`).join('')}</div>`);
      }
      if (bankers.length >= 2) {
        const legs = bankers.slice(0,2);
        const comb = (legs[0].mlOdd * legs[1].mlOdd).toFixed(2);
        cards.push(`<div class="parlay-card"><div style="display:flex;justify-content:space-between;"><strong>🛡️ 价值胜负 2串1 (≥1.35)</strong><span class="badge b-green">${comb}倍</span></div>${legs.map(x=>`<div class="parlay-leg" onclick="openSheet('${x.g.game_id}')"><span>${x.g.away_team_cn}@${x.g.home_team_cn} (${x.sc.toFixed(0)}分)</span><strong>${x.mlLbl} @${x.mlOdd.toFixed(2)}</strong></div>`).join('')}</div>`);
      } else {
        cards.push(`<div class="parlay-card"><strong>🛡️ 价值胜负 2串1 (剔除&lt;1.35蚊子肉)</strong><div style="font-size:12px;color:#fbbf24;margin-top:6px;">🛑 符合 ≥1.35 赔率的真稳胆仅 ${bankers.length} 场，今日不出独赢串，优先看让分/大小分！</div></div>`);
      }

      wrap.innerHTML = `<div class="parlay-wrap"><div style="font-size:13px;font-weight:800;color:#fecdd3;">🧩 CBA 硬核单选配串参考（优先让分/大小分 · 剔除&lt;1.35蚊子肉 · 全中才算红）</div><div class="parlay-grid">${cards.join('')}</div></div>`;
    }

    function renderGames() {
      let list = (DATA.games || []).filter(g => curStatus === 'ALL' ? true : (curStatus === 'SCHEDULED' ? (g.status === 'SCHEDULED' || g.status === 'LIVE') : g.status === 'FINISHED'));
      if (curPool === 'BANKER') list = list.filter(g => g.prediction && g.prediction.confidence?.is_ml_banker);
      if (curPool === 'SPREAD') list = list.filter(g => g.prediction && g.prediction.confidence?.is_spread_play);
      if (curPool === 'TOTAL') list = list.filter(g => g.prediction && g.prediction.confidence?.is_total_play);

      if (curStatus === 'SCHEDULED') {
        list.sort((a,b) => ((b.prediction?.confidence?.rank_score ?? b.prediction?.confidence?.score) || -1) - ((a.prediction?.confidence?.rank_score ?? a.prediction?.confidence?.score) || -1));
      }
      renderParlays(list);

      const grid = document.getElementById('gamesGrid');
      if (!list.length) {
        grid.innerHTML = '<div class="box" style="color:var(--muted);">当前筛选下暂无 CBA 比赛</div>';
        return;
      }
      grid.innerHTML = list.map((g, idx) => {
        const p = g.prediction, c = p?.confidence || {}, od = latestOdds(g);
        const scoreTxt = g.home_score != null ? `${g.away_score} : ${g.home_score}` : (p ? `预计 ${formatProjScore(p.final_away_pts, p.final_home_pts, p.recommended_ml)}` : 'VS');
        const mlSide = p ? (p.recommended_ml === 'H' ? `${g.home_team_cn}胜` : `${g.away_team_cn}胜`) : '-';
        const mlOdd = p ? (p.recommended_ml === 'H' ? od.home_ml : od.away_ml) : null;
        const mlProb = p ? ((p.recommended_ml === 'H' ? p.prob_home : p.prob_away)*100).toFixed(0)+'%' : '';
        const spTxt = p && p.spread_line != null && p.spread_pick
          ? (p.spread_pick === 'HOME_COVER' ? `${g.home_team_cn}${p.spread_line>0?'+':''}${p.spread_line}` : `${g.away_team_cn}${-p.spread_line>0?'+':''}${-p.spread_line}`)
          : '待开盘';
        const ouTxt = p && p.total_line != null && p.total_pick
          ? (p.total_pick === 'OVER' ? `大分 >${p.total_line}` : `小分 <${p.total_line}`)
          : '待开盘';
        const fat = p?.fatigue || {};
        const b2bTag = (fat.home_b2b ? `<span class="badge b-yellow">🔋${g.home_team_cn}背靠背</span>` : '') + (fat.away_b2b ? `<span class="badge b-yellow">🔋${g.away_team_cn}背靠背</span>` : '');
        const bands = (p?.margin_bands || []).slice(0,2);

        return `
          <div class="card light-${p?.traffic_light || 'YELLOW'}" onclick="openSheet('${g.game_id}')">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
              <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
                <span class="badge b-muted">${g.stage_tag || '常规赛'}</span>
                ${p ? `<span class="badge b-gold">No.${idx+1} · ${c.score.toFixed(0)}分</span>` : ''}
                <span style="font-size:11px;color:var(--muted);">北京时间 ${(g.kickoff_bjt||'').slice(5)} ${p?.is_locked?'🔒锁盘':''}</span>
                ${p?.created_bjt ? `<span style="font-size:10px;color:#64748b;">更新 ${p.created_bjt}</span>` : ''}
              </div>
              ${p ? lightBadge(p.traffic_light) : '<span class="badge b-muted">待出模型</span>'}
            </div>

            <div class="matchup">
              <div>${confBadge(g.away_conf)} ${g.away_team_cn}<span style="font-size:11px;color:var(--muted);font-weight:500;">(客 ${g.away_record||''})</span></div>
              <div class="score-pill">${scoreTxt}</div>
              <div>${g.home_team_cn}<span style="font-size:11px;color:var(--muted);font-weight:500;">(主 ${g.home_record||''})</span> ${confBadge(g.home_conf)}</div>
            </div>

            ${p ? `
              <div class="prob-bar"><div class="pb-a" style="width:${(p.prob_away*100).toFixed(1)}%"></div><div class="pb-h" style="width:${(p.prob_home*100).toFixed(1)}%"></div></div>
              <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);">
                <span>客胜 ${(p.prob_away*100).toFixed(1)}%</span>
                <span>预计主净胜 <strong style="color:#fff;">${p.final_margin>0?'+':''}${p.final_margin.toFixed(1)}</strong> · 总分 ${p.final_total.toFixed(1)}</span>
                <span>主胜 ${(p.prob_home*100).toFixed(1)}%</span>
              </div>
              <div class="tri-grid">
                <div class="tri-box ${c.is_spread_play?'elite':''}"><span style="${c.is_spread_play?'color:#fde047;font-weight:700;':''}">${c.is_spread_play?'① 💎 让分精选':'① 让分参考'}</span><strong>${spTxt}</strong><span style="color:var(--blue);">${p.spread_prob?`${(p.spread_prob*100).toFixed(0)}% (差+${(p.spread_edge||0).toFixed(1)})`:'-'}</span></div>
                <div class="tri-box ${c.is_total_play?'elite':''}"><span style="${c.is_total_play?'color:#fde047;font-weight:700;':''}">${c.is_total_play?'② 🔥 大小分精选':'② 大小分参考'}</span><strong>${ouTxt}</strong><span style="color:#fb923c;">${p.total_prob?`${(p.total_prob*100).toFixed(0)}% (差+${(p.total_edge||0).toFixed(1)})`:'-'}</span></div>
                <div class="tri-box ${c.is_ml_banker?'elite':''}" style="${c.is_ml_low_odds?'opacity:.78;border-color:rgba(248,113,113,.35);':''}"><span style="${c.is_ml_banker?'color:#4ade80;font-weight:700;':(c.is_ml_low_odds?'color:#f87171;':'')}">${c.is_ml_banker?'③ 🛡️ 价值独赢':(c.is_ml_low_odds?'③ 独赢(低赔)':'③ 独赢参考')}</span><strong>${mlSide}${mlOdd?` @${mlOdd.toFixed(2)}`:''}</strong><span style="color:${c.is_ml_low_odds?'#f87171':'#4ade80'};">${c.is_ml_low_odds?'⚠️低赔勿单买':`胜率 ${mlProb}`}</span></div>
              </div>
              <div class="pill-row">
                <span style="font-size:11px;color:var(--muted);">胜分差前2:</span>
                ${bands.map(b=>`<span class="badge b-muted">${b.label} ${(b.prob*100).toFixed(0)}%</span>`).join('')}
                ${b2bTag}
                ${g.gpt_intel ? (g.gpt_intel.risk_level==='HIGH' ? '<span class="badge b-red">🤖GPT高危预警</span>' : '<span class="badge b-muted">🤖GPT已风控</span>') : ''}
              </div>
            ` : `<div style="font-size:12px;color:var(--muted);margin-top:6px;">等待临场窗口生成三层量化预测</div>`}
          </div>`;
      }).join('');
    }

    function openSheet(gid) {
      const g = (DATA.games || []).find(x => x.game_id === gid);
      if (!g) return;
      const p = g.prediction;
      const sheet = document.getElementById('sheet');
      if (!p) {
        sheet.innerHTML = `<div style="display:flex;justify-content:space-between;margin-bottom:10px;"><strong>${g.away_team_cn} @ ${g.home_team_cn}</strong><button class="btn" onclick="closeSheet()">关闭</button></div><div class="box">暂未生成预测</div>`;
        document.getElementById('modal').classList.add('open');
        return;
      }
      const c = p.confidence || {};
      const inj = p.injuries || {};
      const fat = p.fatigue || {};
      const ev = p.value_ev || {};
      const gi = g.gpt_intel || null;
      const giBadge = gi ? (gi.risk_level === 'HIGH' ? '<span class="badge b-red">高危预警</span>' : (gi.risk_level === 'LOW' ? '<span class="badge b-green">低风险</span>' : '<span class="badge b-yellow">中风险留意</span>')) : '';
      const giHtml = gi ? `
        <div class="box" style="border-color:rgba(56,189,248,.48);background:linear-gradient(135deg,rgba(14,165,233,.09),rgba(20,27,41,.95));">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
            <h4 style="margin:0;color:#7dd3fc;">🤖 GPT 外援与盘口风控官（只读参考 · 不干扰数理底盘）</h4>
            ${giBadge}
          </div>
          <div style="font-size:13px;font-weight:800;color:#fff;margin-bottom:6px;">${gi.headline || ''}</div>
          ${(gi.watch_points||[]).length ? `<div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">${gi.watch_points.map(x=>`<div>• ${x}</div>`).join('')}</div>` : ''}
          ${gi.cold_water ? `<div style="font-size:12px;padding:7px 9px;border-radius:8px;background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.38);color:#fca5a5;"><strong>🧊 翻车暗雷提醒：</strong>${gi.cold_water}</div>` : ''}
          <div style="font-size:10px;color:var(--muted);margin-top:5px;">引擎通道：${gi.provider || 'GPT'} · 更新于 ${(gi.updated_at||'').slice(0,16).replace('T',' ')} UTC</div>
        </div>` : '';
      const bands = p.margin_bands || [];

      sheet.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <div>
            <div style="font-size:11px;color:#fb7185;">北京时间 ${g.kickoff_bjt} · ${g.stage_tag || ''} · ${g.venue || ''} · 预测更新 ${p.created_bjt || ''} ${p.is_locked?'🔒已锁盘':''}</div>
            <div style="font-size:18px;font-weight:800;">${g.away_team_cn}(客) @ ${g.home_team_cn}(主)</div>
          </div>
          <button class="btn" onclick="closeSheet()">✕ 关闭</button>
        </div>
        <div class="box">
          <h4>🎯 综合研判（${c.stars} ${c.score.toFixed(0)}分 · ${c.tier}）</h4>
          <div style="font-size:13px;color:#fbbf24;font-weight:700;margin-bottom:6px;">${c.play_advice || ''}</div>
          <div style="font-size:12px;margin-bottom:4px;">预计比分：<strong>${g.away_team_cn}(客) ${formatProjScore(p.final_away_pts, p.final_home_pts, p.recommended_ml)} ${g.home_team_cn}(主)</strong>（精确 ${p.final_away_pts.toFixed(1)}:${p.final_home_pts.toFixed(1)} · 底盘 ${p.base_away_pts.toFixed(1)}:${p.base_home_pts.toFixed(1)} · 旅途体能 ${p.fatigue_delta>=0?'+':''}${p.fatigue_delta}）</div>
          ${inj.market_anchor && (inj.market_anchor.applied_margin || inj.market_anchor.applied_total) ? `<div style="font-size:11px;color:#94a3b8;margin-bottom:4px;">📐 盘口锚定校准：纯基本面主净胜 ${inj.market_anchor.raw_margin>=0?'+':''}${inj.market_anchor.raw_margin} / 总分 ${inj.market_anchor.raw_total} → 结合盘口(${inj.market_anchor.mkt_margin!=null?(inj.market_anchor.mkt_margin>=0?'+':'')+inj.market_anchor.mkt_margin:'-'} / ${inj.market_anchor.mkt_total??'-'})校准为 <strong>${inj.market_anchor.final_margin>=0?'+':''}${inj.market_anchor.final_margin} / ${inj.market_anchor.final_total}</strong></div>` : ''}
          <div style="font-size:12px;color:var(--blue);">${p.traffic_note || ''}</div>
          <div style="font-size:12px;color:var(--muted);margin-top:4px;">${p.odds_trend_note || ''}</div>
          ${ev.best_value ? `<div style="margin-top:6px;"><span class="badge b-green">💎 正EV高性价比：${ev.best_value.market} ${ev.best_value.label} (+${ev.best_value.ev_pct}%)</span></div>` : ''}
        </div>
        ${giHtml}
        <div class="box">
          <h4>📊 胜分差概率前 4 档</h4>
          <div class="pill-row">${bands.map(b=>`<span class="badge b-gold">${b.label} · ${(b.prob*100).toFixed(1)}%</span>`).join('')}</div>
        </div>
        <div class="box">
          <h4>🔋 旅途体能与 ℹ️ 伤病透明度说明</h4>
          <div style="font-size:12px;margin-bottom:6px;">${fat.summary || '常规休整'}${fat.flight_km ? ` · 客队飞行约 ${Math.round(fat.flight_km)} 公里` : ''}</div>
          <div style="font-size:12px;color:#fde047;">${inj.summary || 'ℹ️ CBA联盟无官方结构化伤病接口，已启用临场跳盘熔断与GPT风控'}</div>
        </div>
      `;
      document.getElementById('modal').classList.add('open');
    }

    function renderReviews() {
      const wrap = document.getElementById('revWrap');
      const rs = (DATA.reviews && DATA.reviews.summary) || {};
      const items = (DATA.reviews && DATA.reviews.items) || [];
      const au = rs.audit_summary;
      const btBeta = rs.beta_summary;
      const se = rs.spread_elite;
      const oe = rs.total_elite;
      const nr = rs.non_red_summary;
      const auditBanner = `
        <div class="box" style="border-color:rgba(34,197,94,.45);background:linear-gradient(135deg,rgba(34,197,94,.08),rgba(20,27,41,.95));padding:10px 12px;font-size:12px;">
          <div><strong style="color:#4ade80;">🔒 CBA 公开实盘公证期（${rs.audit_start_date || DATA.audit_start_date} ~ ${rs.audit_end_date || DATA.audit_end_date} · ${DATA.model_version || 'cba-v1.7'} 参数封冻 14 天）：</strong>${au ? `已公证 <strong>${au.total}</strong> 场（锁盘 ${au.locked_count}/${au.total}）· 让分 ${au.spread_total?`${au.spread_hits}/${au.spread_total}(${(au.spread_acc*100).toFixed(1)}%)`:'-'} · 大小 ${au.total_ou_count?`${au.total_ou_hits}/${au.total_ou_count}(${(au.total_ou_acc*100).toFixed(1)}%)`:'-'} · 独赢 ${au.ml_hits}/${au.total}(${(au.ml_acc*100).toFixed(1)}%)` : '<span style="color:#fde047;">v1.7 新公证期即将启跑（前序 v1.6 与内测期历史全账完整保留），期间严禁改动任何模型参数！</span>'}</div>
          ${btBeta ? `<div style="margin-top:4px;color:var(--muted);">🧪 内测调优期（12-07 ~ 12-10 历史明牌保留）：共 ${btBeta.total} 场 · 独赢 ${btBeta.ml_hits}/${btBeta.total}(${(btBeta.ml_acc*100).toFixed(1)}%)${btBeta.ml_profit!=null?` ${btBeta.ml_profit>=0?'+':''}${btBeta.ml_profit}元`:''} · 让分 ${btBeta.spread_total?`${btBeta.spread_hits}/${btBeta.spread_total}(${(btBeta.spread_acc*100).toFixed(1)}%)`:'-'}${btBeta.spread_profit!=null?` ${btBeta.spread_profit>=0?'+':''}${btBeta.spread_profit}元`:''} · 大小 ${btBeta.total_ou_count?`${btBeta.total_ou_hits}/${btBeta.total_ou_count}(${(btBeta.total_ou_acc*100).toFixed(1)}%)`:'-'}</div>` : ''}
        </div>`;

      if (!items.length) {
        wrap.innerHTML = auditBanner + `<div class="box"><div style="color:var(--muted);font-size:13px;">首日 CBA 赛程已完成建仓与 Kambi 抓盘，待比赛完场后自动结算四维战绩！</div></div>`;
        return;
      }

      const eliteBar = (se || oe || nr) ? `
        <div class="pill-row" style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--border);">
          <span style="font-size:11px;color:#fde047;font-weight:700;">🎯 可执行跟单专项账本（剔除🔴红灯跳过局）：</span>
          ${se ? `<span class="badge ${(se.profit||0)>=0?'b-green':'b-red'}">💎 让分精选 ${se.hits}/${se.total} (${(se.acc*100).toFixed(1)}%)${se.profit!=null?` · ${se.profit>=0?'+':''}${se.profit}元 (ROI ${se.roi>=0?'+':''}${se.roi}%)`:''}</span>` : ''}
          ${oe ? `<span class="badge ${(oe.profit||0)>=0?'b-green':'b-red'}">🔥 大小精选 ${oe.hits}/${oe.total} (${(oe.acc*100).toFixed(1)}%)${oe.profit!=null?` · ${oe.profit>=0?'+':''}${oe.profit}元 (ROI ${oe.roi>=0?'+':''}${oe.roi}%)`:''}</span>` : ''}
          ${nr ? `<span class="badge b-muted">🛡️ 非红灯全场(${nr.total}场)：独赢 ${nr.ml_hits}/${nr.total}(${(nr.ml_acc*100).toFixed(0)}%) · 让分 ${nr.spread_total?`${nr.spread_hits}/${nr.spread_total}(${(nr.spread_acc*100).toFixed(0)}%)`:'-'}${nr.spread_profit!=null?` ${nr.spread_profit>=0?'+':''}${nr.spread_profit}元`:''}</span>` : ''}
        </div>` : '';

      const prDays = (rs.parlay_review && rs.parlay_review.by_day) || {};
      const prHtml = Object.keys(prDays).length ? `
        <div class="box">
          <h4>🧩 赛前锁死配串复盘（必须全中才算红，错1场返0元亏100元）</h4>
          ${Object.entries(prDays).map(([d, pls]) => `
            <div style="font-size:12px;font-weight:700;color:#fb7185;margin:8px 0 4px;">📅 ${d}</div>
            <div class="parlay-grid">${pls.map(pl => `
              <div class="parlay-card" style="border-color:${pl.hit?'rgba(34,197,94,.55)':'rgba(239,68,68,.45)'};">
                <div style="display:flex;justify-content:space-between;"><strong>${pl.icon} ${pl.name} 🔒</strong><strong style="color:${pl.push?'#fbbf24':(pl.hit?'#4ade80':'#f87171')};">${pl.push?'⚖️走水退本':(pl.hit?'✅全中红单':`❌错${pl.miss_legs}场·返0`)} ${pl.profit!=null?(pl.profit>=0?`+${pl.profit}元`:`${pl.profit}元`):''}</strong></div>
                ${pl.legs.map(l=>`<div class="parlay-leg" style="cursor:default;"><span>${l.match}</span><span>${l.pick} → <strong style="color:${l.push?'#fbbf24':(l.hit?'#4ade80':'#f87171')};">${l.score} ${l.push?'走水':(l.hit?'对':'错')}</strong></span></div>`).join('')}
              </div>`).join('')}
            </div>`).join('')}
        </div>` : '';

      wrap.innerHTML = `
        ${auditBanner}
        <div class="box">
          <h4>🏆 CBA 全历史四维实盘战绩汇总（共 ${rs.total} 场 · 已锁盘 ${rs.locked_count||0}/${rs.total} 场）</h4>
          <div class="pill-row">
            <span class="badge b-gold">💎 让分(ATS) ${rs.spread_total?`${rs.spread_hits}/${rs.spread_total} (${(rs.spread_acc*100).toFixed(1)}%)`:'-'}</span>
            ${rs.spread_profit!=null?`<span class="badge ${rs.spread_profit>=0?'b-green':'b-red'}">让分均注100元 ${rs.spread_profit>=0?'+':''}${rs.spread_profit}元 (ROI ${rs.spread_roi>=0?'+':''}${rs.spread_roi}%)</span>`:''}
            <span class="badge b-gold">🔥 大小分 ${rs.total_ou_count?`${rs.total_ou_hits}/${rs.total_ou_count} (${(rs.total_ou_acc*100).toFixed(1)}%)`:'-'}</span>
            ${rs.total_ou_profit!=null?`<span class="badge ${rs.total_ou_profit>=0?'b-green':'b-red'}">大小均注100元 ${rs.total_ou_profit>=0?'+':''}${rs.total_ou_profit}元 (ROI ${rs.total_ou_roi>=0?'+':''}${rs.total_ou_roi}%)</span>`:''}
            <span class="badge b-muted">独赢胜负 ${rs.ml_hits}/${rs.total} (${(rs.ml_acc*100).toFixed(1)}%)</span>
            ${rs.ml_profit!=null?`<span class="badge ${rs.ml_profit>=0?'b-green':'b-red'}">独赢均注100元 ${rs.ml_profit>=0?'+':''}${rs.ml_profit}元 (ROI ${rs.ml_roi>=0?'+':''}${rs.ml_roi}%)</span>`:''}
            <span class="badge b-muted">前2胜分差 ${rs.band_top2_hits}/${rs.total} (${(rs.band_top2_acc*100).toFixed(1)}%)</span>
          </div>
          ${eliteBar}
        </div>
        ${prHtml}
        ${items.map(r => {
          const predSc = (r.final_away_pts != null && r.final_home_pts != null) ? formatProjScore(r.final_away_pts, r.final_home_pts, r.recommended_ml) : null;
          const predMl = r.recommended_ml === 'H' ? `${r.home_team_cn}胜` : `${r.away_team_cn}胜`;
          const predSp = (r.spread_line != null && r.spread_pick) ? (r.spread_pick === 'HOME_COVER' ? `${r.home_team_cn}${r.spread_line>0?'+':''}${r.spread_line}` : `${r.away_team_cn}${-r.spread_line>0?'+':''}${-r.spread_line}`) : null;
          const predOu = (r.total_line != null && r.total_pick) ? (r.total_pick === 'OVER' ? `大分>${r.total_line}` : `小分<${r.total_line}`) : null;
          const predBits = [predSp ? `让分 ${predSp}` : '', predOu ? `大小 ${predOu}` : '', `独赢 ${predMl}`].filter(Boolean).join(' · ');
          const pnlBits = [
            r.spread_profit != null ? `让分 <strong style="color:${r.spread_profit>=0?'#4ade80':'#f87171'};">${r.spread_profit>=0?'+':''}${r.spread_profit}元</strong>` : '',
            r.total_profit != null ? `大小 <strong style="color:${r.total_profit>=0?'#4ade80':'#f87171'};">${r.total_profit>=0?'+':''}${r.total_profit}元</strong>` : '',
            r.ml_profit != null ? `独赢 <strong style="color:${r.ml_profit>=0?'#4ade80':'#f87171'};">${r.ml_profit>=0?'+':''}${r.ml_profit}元</strong>` : '',
          ].filter(Boolean).join(' ｜ ');
          return `
          <div class="box">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
              <strong>${r.away_team_cn}(客) <span style="color:${r.ml_hit?'#4ade80':'#f87171'};">${r.actual_away_score} - ${r.actual_home_score}</span> ${r.home_team_cn}(主) <span style="font-size:11px;color:var(--muted);">(${(r.kickoff_bjt||'').slice(5)} · ${(r.confidence_score||0).toFixed(0)}分${r.is_locked?' · 🔒锁盘':''})</span></strong>
              <div style="display:flex;gap:4px;flex-wrap:wrap;">
                ${r.spread_hit!=null?`<span class="badge ${r.spread_hit?'b-green':'b-red'}">让分${r.spread_hit?'✅':'❌'}</span>`:''}
                ${r.total_hit!=null?`<span class="badge ${r.total_hit?'b-green':'b-red'}">大小${r.total_hit?'✅':'❌'}</span>`:''}
                <span class="badge ${r.ml_hit?'b-green':'b-red'}">独赢${r.ml_hit?'✅':'❌'}</span>
                <span class="badge ${r.band_top2_hit?'b-gold':'b-muted'}">胜分差${r.band_top2_hit?'🎯中':'❌偏'}</span>
              </div>
            </div>
            ${predSc ? `<div style="font-size:12px;color:#e2e8f0;margin-bottom:4px;">🎯 赛前预测：<strong>${r.away_team_cn} ${predSc} ${r.home_team_cn}</strong> <span style="color:#94a3b8;">（精确 ${Number(r.final_away_pts).toFixed(1)}:${Number(r.final_home_pts).toFixed(1)} · 总分 ${Number(r.final_total).toFixed(1)} ｜ ${predBits}）</span></div>` : ''}
            <div style="font-size:12px;color:var(--muted);">${r.root_cause_analysis}${pnlBits ? ` · 均注100元：${pnlBits}` : ''}</div>
          </div>`;
        }).join('')}
      `;
    }

    function renderBacktest() {
      const wrap = document.getElementById('btWrap');
      const bt = DATA.backtest;
      if (!bt) { wrap.innerHTML = '<div class="box">暂无回测数据</div>'; return; }
      const tiers = (bt.details && bt.details.tier_summaries) || [];
      const recent = (bt.details && bt.details.recent_games) || [];
      wrap.innerHTML = `
        <div class="box">
          <h4>🧪 本赛季 CBA 无未来函数滚动回测（${bt.date_from} ~ ${bt.date_to}，共 ${bt.total_games} 场常规赛 · 0 赔率偷看）</h4>
          <div class="pill-row">
            <span class="badge b-green">纯数理全量胜率 ${(bt.ml_accuracy*100).toFixed(1)}%</span>
            <span class="badge b-gold">概率精准度(Brier) ${bt.brier_score}</span>
            <span class="badge b-muted">平均分差误差 ${bt.margin_mae} 分</span>
            <span class="badge b-muted">平均总分误差 ${bt.total_mae} 分</span>
          </div>
        </div>
        <div class="box">
          <h4>🎯 按模型预计分差分层验准</h4>
          <table>
            <thead><tr><th>强弱分层</th><th>回测样本</th><th>胜负命中率</th><th>平均分差误差</th><th>概率精准度(Brier)</th></tr></thead>
            <tbody>${tiers.map(t=>`<tr><td><strong>${t.tier}</strong></td><td>${t.total} 场</td><td style="color:${t.acc>=0.7?'#4ade80':'#facc15'};font-weight:800;">${t.hits}/${t.total} (${(t.acc*100).toFixed(1)}%)</td><td>${t.margin_mae} 分</td><td>${t.brier}</td></tr>`).join('')}</tbody>
          </table>
        </div>
        <div class="box">
          <h4>📋 最近 40 场 CBA 无作弊回测抽查明细（统一 客@主）</h4>
          <table>
            <thead><tr><th>日期</th><th>对阵(客@主)</th><th>预计比分</th><th>实际比分</th><th>独赢</th><th>胜分差前2</th></tr></thead>
            <tbody>${recent.map(r=>`<tr><td>${r.date}</td><td>${r.away_cn} @ ${r.home_cn}</td><td>${r.pred_away_pts}:${r.pred_home_pts}</td><td><strong>${r.actual_score.replace('-',':')}</strong></td><td>${r.hit?'<span style="color:#4ade80;">✅中</span>':'<span style="color:#f87171;">❌偏</span>'}</td><td>${r.band_top2_hit?'<span style="color:#facc15;">🎯中</span>':'<span style="color:var(--muted);">偏</span>'}</td></tr>`).join('')}</tbody>
          </table>
        </div>
      `;
    }

    boot();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    print(json.dumps(export_static_site(), ensure_ascii=False, indent=2))
