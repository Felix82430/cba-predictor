"""
CBA GitHub Actions 0 成本云端定时任务入口（与足球深夜、NBA 早晨完全错峰！）
北京时间作息：
- 11:23 (daily_noon)    : 午间当日 CBA 赛程与初盘预告
- 16:23 / 17:23 / 18:23 (prematch_lock) : 赛前 3.25h 终审锁单（覆盖 19:35 / 20:00 开球）
- 22:23 / 23:23 (daily_review) : 当晚 CBA 全部完场后四维自动复盘 + 飞书复盘卡
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from data_sources.cba_feeds import fetch_cba_scoreboard
from database import (
    get_conn,
    get_latest_prediction,
    get_odds_history,
    has_auto_pushed,
    init_db,
    insert_odds_snapshot,
    list_games_with_predictions,
    list_reviews,
    mark_auto_pushed,
    mark_feishu_pushed,
    prune_redundant_predictions,
    purge_invalid_games,
    upsert_game,
)
from engine.cba_predictor import CBA_CACHE, predict_cba_game
from engine.cba_review import review_finished_cba_games, summarize_cba_reviews
from notify.feishu_bot import build_cba_daily_card, build_cba_review_card, send_feishu_card

BJT = timezone(timedelta(hours=8))


def sync_cba(days_back: int = 4, days_ahead: int = 6) -> Dict[str, int]:
    purged = purge_invalid_games()
    games = fetch_cba_scoreboard(days_back=days_back, days_ahead=days_ahead, force_refresh=True)
    snaps = 0
    for g in games:
        odds = g.pop("odds", {}) or {}
        upsert_game(g)
        gid = g["game_id"]
        if insert_odds_snapshot(
            gid, odds.get("source", "Kambi"),
            odds.get("home_ml"), odds.get("away_ml"),
            odds.get("spread_home"), odds.get("spread_home_odds"), odds.get("spread_away_odds"),
            odds.get("over_under_line"), odds.get("over_odds"), odds.get("under_odds"),
        ):
            snaps += 1
    return {"synced_games": len(games), "new_odds_snapshots": snaps, "purged_invalid_games": purged}


def run_daily_brief(slot_tag: str, label: str, force: bool = False) -> Dict[str, Any]:
    now_bjt = datetime.now(BJT)
    push_key = f"cba_brief_{now_bjt.strftime('%Y-%m-%d')}_{slot_tag}"
    if not force and has_auto_pushed(push_key):
        return {"ok": True, "skipped": True, "reason": f"今日 {label} 已推送"}

    sync_res = sync_cba(days_back=4, days_ahead=6)
    now_utc = datetime.now(timezone.utc)
    rows = list_games_with_predictions(status="SCHEDULED", limit=60)
    target = []
    for r in rows:
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
            hrs = (kdt - now_utc).total_seconds() / 3600.0
            if 0.2 <= hrs <= 24.0:
                target.append(r)
        except Exception:
            continue
    if not target:
        return {"ok": True, "count": 0, "sync": sync_res, "note": "未来24小时无 CBA 比赛"}

    CBA_CACHE.ensure_loaded()
    bundle = []
    for r in target:
        ex = get_latest_prediction(r["game_id"])
        if ex and ex.get("is_locked"):
            pred = ex
        else:
            pred = predict_cba_game(r, stage="PREMATCH", lock=False)
        bundle.append({"game": r, "prediction": pred})

    card = build_cba_daily_card(bundle, title_suffix=f"{now_bjt.strftime('%m月%d日')} {label}（共{len(bundle)}场）")
    res = send_feishu_card(card)
    if res.get("ok"):
        for it in bundle[:10]:
            mark_feishu_pushed(it["prediction"]["id"])
        if not force:
            mark_auto_pushed(push_key, "DAILY_BRIEF", f"{label} 推送 {len(bundle)} 场")
    return {"ok": res.get("ok"), "count": len(bundle), "feishu": res, "sync": sync_res}


def run_prematch_lock(force: bool = False) -> Dict[str, Any]:
    """
    CBA v1.6 赛前终审锁单引擎（抗 GitHub Actions 队列丢单，窗口放宽至开球前 5 小时）：
    - 距开球 90~300 分钟：有 Kambi 盘口即提前锁单
    - 距开球 2~90 分钟：强制兜底锁单，力争 95%+ 锁单率
    """
    sync_res = sync_cba(days_back=2, days_ahead=4)
    now_utc = datetime.now(timezone.utc)
    rows = list_games_with_predictions(status="SCHEDULED", limit=60)
    due = []
    for r in rows:
        pk = f"cba_prelock_{r['game_id']}"
        ex = get_latest_prediction(r["game_id"])
        if not force and (has_auto_pushed(pk) or (ex and ex.get("is_locked"))):
            continue
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
            mins = (kdt - now_utc).total_seconds() / 60.0
            if not (2.0 <= mins <= 300.0):
                continue
            if mins > 90.0:
                oh = get_odds_history(r["game_id"], before_utc=r.get("kickoff_utc"))
                last_od = oh[-1] if oh else {}
                has_line = bool(last_od.get("spread_home") is not None or last_od.get("home_ml") is not None)
                if not has_line:
                    continue
            due.append((kdt, mins, r))
        except Exception:
            continue
    if not due:
        return {"ok": True, "count": 0, "sync": sync_res, "note": "当前无处于赛前5小时锁单窗口的 CBA 比赛"}

    CBA_CACHE.ensure_loaded()
    bundle = []
    skipped_started = 0
    for kdt, mins, r in due:
        if datetime.now(timezone.utc) >= kdt:
            skipped_started += 1
            continue
        pred = predict_cba_game(r, stage="FINAL", lock=True)
        bundle.append({"game": r, "prediction": pred})

    if not bundle:
        return {"ok": True, "count": 0, "skipped_started": skipped_started, "sync": sync_res}

    card = build_cba_daily_card(bundle, title_suffix=f"⚡ 赛前终审锁单（已锁盘·{len(bundle)}场）")
    res = send_feishu_card(card)
    if res.get("ok"):
        for it in bundle[:10]:
            mark_feishu_pushed(it["prediction"]["id"])
            if not force:
                mark_auto_pushed(f"cba_prelock_{it['game']['game_id']}", "PREMATCH_LOCK", it["game"]["home_team_cn"])
    return {"ok": res.get("ok"), "count": len(bundle), "skipped_started": skipped_started, "feishu": res, "sync": sync_res}


def run_daily_review(force: bool = False, push_feishu: bool = True) -> Dict[str, Any]:
    now_bjt = datetime.now(BJT)
    today_bjt = now_bjt.strftime("%Y-%m-%d")
    pk = f"cba_review_{today_bjt}"

    sync_res = sync_cba(days_back=4, days_ahead=6)
    newly = review_finished_cba_games()
    pruned = prune_redundant_predictions(keep_days=7)

    if not push_feishu or (not force and has_auto_pushed(pk)):
        return {"ok": True, "newly_reviewed": len(newly), "feishu_skipped": True, "pruned": pruned, "sync": sync_res}

    all_revs = list_reviews(limit=5000)
    today_revs = [r for r in all_revs if str(r.get("kickoff_bjt") or "")[:10] == today_bjt]
    report_batch = newly if newly else today_revs
    if not report_batch:
        return {"ok": True, "newly_reviewed": 0, "pruned": pruned, "sync": sync_res, "note": "今日暂无可推送复盘场次"}

    summary = summarize_cba_reviews(all_revs)
    res = send_feishu_card(build_cba_review_card(summary, report_batch))
    if res.get("ok") and not force and now_bjt.hour >= 22:
        mark_auto_pushed(pk, "DAILY_REVIEW", f"CBA复盘推送 {len(report_batch)} 场")
    return {"ok": res.get("ok"), "newly_reviewed": len(newly), "reported_count": len(report_batch), "pruned": pruned, "feishu": res, "sync": sync_res}


def _needs_prediction_refresh(
    game: Dict[str, Any],
    pred: Optional[Dict[str, Any]],
    hrs_to_kickoff: float,
    force_refresh_stale: bool = False,
) -> tuple[bool, str]:
    if pred is None:
        return True, "首次生成预测"
    if pred.get("is_locked"):
        return False, "已锁盘保护"
    odds_hist = get_odds_history(game["game_id"], before_utc=game.get("kickoff_utc"))
    if odds_hist:
        last_od = odds_hist[-1]
        if pred.get("spread_line") is None and last_od.get("spread_home") is not None:
            return True, "让分盘首次开出"
        if pred.get("total_line") is None and last_od.get("over_under_line") is not None:
            return True, "大小分盘首次开出"
        if pred.get("spread_line") is not None and last_od.get("spread_home") is not None:
            if abs(float(last_od["spread_home"]) - float(pred["spread_line"])) >= 1.0:
                return True, "让分盘实质变动"
        if pred.get("total_line") is not None and last_od.get("over_under_line") is not None:
            if abs(float(last_od["over_under_line"]) - float(pred["total_line"])) >= 1.5:
                return True, "大小分盘实质变动"
    if force_refresh_stale:
        return True, "手动强制刷新"
    try:
        pdt = datetime.fromisoformat(str(pred["created_at"]).replace("Z", "+00:00"))
        age_hrs = (datetime.now(timezone.utc) - pdt).total_seconds() / 3600.0
        if hrs_to_kickoff <= 24.0 and age_hrs >= 3.5:
            return True, f"临近赛程超{age_hrs:.1f}h自动刷新"
        if hrs_to_kickoff <= 60.0 and age_hrs >= 10.0:
            return True, f"预测已过{age_hrs:.1f}h例行刷新"
    except Exception:
        pass
    return False, "最新有效"


def ensure_upcoming_predicted_for_web(max_per_run: int = 24, force_refresh_stale: bool = False) -> int:
    now_utc = datetime.now(timezone.utc)
    rows = list_games_with_predictions(status="SCHEDULED", limit=60)
    todo = []
    for r in rows:
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
            hrs = (kdt - now_utc).total_seconds() / 3600.0
            if not (0.05 <= hrs <= 72.0):
                continue
        except Exception:
            continue
        ex = get_latest_prediction(r["game_id"])
        need, reason = _needs_prediction_refresh(r, ex, hrs, force_refresh_stale=force_refresh_stale)
        if need:
            todo.append((hrs, r, reason))
    if not todo:
        return 0
    todo.sort(key=lambda x: x[0])
    batch = todo[:max_per_run]
    CBA_CACHE.ensure_loaded()
    done = 0
    for _, r, _ in batch:
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
            if datetime.now(timezone.utc) >= kdt:
                continue
        except Exception:
            pass
        predict_cba_game(r, stage="PREMATCH", lock=False)
        done += 1
    return done


def run_auto() -> Dict[str, Any]:
    now_bjt = datetime.now(BJT)
    h = now_bjt.hour
    out: Dict[str, Any] = {"bjt_time": now_bjt.strftime("%Y-%m-%d %H:%M")}
    out["daily_review"] = run_daily_review(push_feishu=(h >= 22 or h <= 1))
    if 10 <= h <= 15:
        out["daily_noon"] = run_daily_brief("1130", "午间初盘预告")
    out["prematch_lock"] = run_prematch_lock()
    out["web_refreshed"] = ensure_upcoming_predicted_for_web()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="CBA 云端定时任务")
    parser.add_argument("--task", default="auto", choices=["auto", "daily_noon", "prematch_lock", "daily_review"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    init_db()
    if args.task == "daily_noon":
        res = run_daily_brief("1130", "午间初盘预告", force=args.force)
    elif args.task == "prematch_lock":
        res = run_prematch_lock(force=args.force)
    elif args.task == "daily_review":
        res = run_daily_review(force=args.force)
    else:
        res = run_auto()
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
