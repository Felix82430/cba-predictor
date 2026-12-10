"""
CBA 纯增量赛后四维复盘引擎（严格全链路 客-主 比分统一 + 赛前锁死配串防走水结算）
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from config import AUDIT_END_DATE, AUDIT_START_DATE
from database import (
    get_conn,
    get_latest_prediction,
    get_prematch_odds_snapshot,
    list_parlay_snapshots,
    now_iso,
    save_review,
)
from engine.cba_model import margin_to_band_code


def review_finished_cba_games(force_recheck: bool = False) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if force_recheck:
            sql = """
                SELECT g.* FROM games g
                WHERE g.status = 'FINISHED'
                  AND g.home_score IS NOT NULL AND g.away_score IS NOT NULL
                  AND EXISTS (SELECT 1 FROM predictions p WHERE p.game_id = g.game_id)
                ORDER BY g.kickoff_utc DESC
            """
        else:
            sql = """
                SELECT g.* FROM games g
                WHERE g.status = 'FINISHED'
                  AND g.home_score IS NOT NULL AND g.away_score IS NOT NULL
                  AND EXISTS (SELECT 1 FROM predictions p WHERE p.game_id = g.game_id)
                  AND NOT EXISTS (SELECT 1 FROM post_match_reviews r WHERE r.game_id = g.game_id)
                ORDER BY g.kickoff_utc DESC
            """
        finished = [dict(r) for r in conn.execute(sql).fetchall()]

    out: List[Dict[str, Any]] = []
    for g in finished:
        gid = g["game_id"]
        pred = get_latest_prediction(gid)
        if not pred:
            continue

        hs, as_ = int(g["home_score"]), int(g["away_score"])
        act_m = hs - as_
        act_t = hs + as_
        act_out = "H" if hs > as_ else "A"

        ml_hit = 1 if pred["recommended_ml"] == act_out else 0
        y_h = 1.0 if act_out == "H" else 0.0
        brier = round((float(pred["prob_home"]) - y_h) ** 2, 4)
        m_err = round(abs(float(pred["final_margin"]) - act_m), 1)
        t_err = round(abs(float(pred["final_total"]) - act_t), 1)

        od_d = get_prematch_odds_snapshot(
            gid,
            g["kickoff_utc"],
            pred_created_at=pred.get("created_at"),
            target_spread=pred.get("spread_line"),
            target_total=pred.get("total_line"),
        )
        ml_odds = od_d.get("home_ml") if pred["recommended_ml"] == "H" else od_d.get("away_ml")
        ml_profit = None
        if ml_odds and float(ml_odds) > 1.0:
            ml_profit = round((float(ml_odds) - 1.0) * 100.0, 1) if ml_hit else -100.0

        spread_hit = None
        spread_profit = None
        if pred.get("spread_line") is not None and pred.get("spread_pick"):
            diff_sp = act_m + float(pred["spread_line"])
            if abs(diff_sp) > 1e-6:
                home_covered = diff_sp > 0
                win_sp = (home_covered and pred["spread_pick"] == "HOME_COVER") or (
                    (not home_covered) and pred["spread_pick"] == "AWAY_COVER"
                )
                spread_hit = 1 if win_sp else 0
                sp_od_raw = od_d.get("spread_home_odds" if pred["spread_pick"] == "HOME_COVER" else "spread_away_odds")
                if sp_od_raw and float(sp_od_raw) > 1.01:
                    spread_profit = round((float(sp_od_raw) - 1.0) * 100.0, 1) if win_sp else -100.0

        total_hit = None
        total_profit = None
        if pred.get("total_line") is not None and pred.get("total_pick"):
            diff_ou = act_t - float(pred["total_line"])
            if abs(diff_ou) > 1e-6:
                is_over = diff_ou > 0
                win_ou = (is_over and pred["total_pick"] == "OVER") or ((not is_over) and pred["total_pick"] == "UNDER")
                total_hit = 1 if win_ou else 0
                ou_od_raw = od_d.get("over_odds" if pred["total_pick"] == "OVER" else "under_odds")
                if ou_od_raw and float(ou_od_raw) > 1.01:
                    total_profit = round((float(ou_od_raw) - 1.0) * 100.0, 1) if win_ou else -100.0

        bands = json.loads(pred.get("margin_bands_json") or "[]")
        act_band = margin_to_band_code(act_m)
        top2_codes = [b["code"] for b in bands[:2]]
        band_hit = 1 if act_band in top2_codes else 0

        if ml_hit:
            attr = "ACCURATE"
            cause = f"【独赢命中】实果 {g['away_team_cn']}(客) {as_}-{hs} {g['home_team_cn']}(主)（主净胜 {act_m:+d} vs 预计 {pred['final_margin']:+.1f}）。"
            sug = "保持当前模型参数，归档为正向样本。"
        else:
            if pred.get("traffic_light") == "RED":
                attr = "RED_WARNED"
                cause = f"【红灯已提前避坑】赛前已亮🔴红灯警告观望，实果 {as_}-{hs}（客-主）印证高危风险。"
                sug = "继续严守红灯跳过纪律。"
            elif abs(act_m) <= 4:
                attr = "CLOSE_VARIANCE"
                cause = f"【最后回合惜败】实果 {as_}-{hs}（客-主，分差仅 {abs(act_m)} 分），属关键球高方差波动。"
                sug = "单场关键球波动属正常方差，切勿盲目改参。"
            else:
                attr = "MODEL_MISS"
                cause = f"【模型偏差】实果 {as_}-{hs}（客-主），预计主净胜 {pred['final_margin']:+.1f} vs 实际 {act_m:+d}（误差 {m_err:.1f} 分），建议核查外援临场出战与末节手感。"
                sug = "记入复盘样本库，等待满 14 天公证期统一校准。"

        rec = {
            "game_id": gid,
            "prediction_id": pred["id"],
            "reviewed_at": now_iso(),
            "actual_home_score": hs,
            "actual_away_score": as_,
            "actual_margin": act_m,
            "actual_total": act_t,
            "ml_hit": ml_hit,
            "spread_hit": spread_hit,
            "total_hit": total_hit,
            "band_top2_hit": band_hit,
            "brier_score": brier,
            "margin_abs_err": m_err,
            "total_abs_err": t_err,
            "ml_odds": round(float(ml_odds), 2) if ml_odds else None,
            "ml_profit": ml_profit,
            "spread_profit": spread_profit,
            "total_profit": total_profit,
            "confidence_score": float(pred.get("confidence_score") or 50.0),
            "attribution_type": attr,
            "root_cause_analysis": cause,
            "tuning_suggestion": sug,
        }
        save_review(rec)
        out.append({**g, **pred, **rec})
    return out


def summarize_cba_reviews(reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not reviews:
        return {
            "total": 0, "locked_count": 0,
            "ml_hits": 0, "ml_acc": 0.0, "ml_profit": None, "ml_roi": None,
            "spread_total": 0, "spread_hits": 0, "spread_acc": None, "spread_profit": None, "spread_roi": None,
            "total_ou_count": 0, "total_ou_hits": 0, "total_ou_acc": None, "total_ou_profit": None, "total_ou_roi": None,
            "band_top2_hits": 0, "band_top2_acc": 0.0,
            "green_total": 0, "green_hits": 0, "green_acc": None,
            "avg_margin_err": None, "avg_total_err": None,
            "audit_start_date": AUDIT_START_DATE, "audit_end_date": AUDIT_END_DATE,
            "audit_summary": None, "beta_summary": None,
            "parlay_review": {"by_day": {}, "totals": []},
        }

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub)
        ml_h = sum(1 for r in sub if r.get("ml_hit"))
        ml_p_list = [r["ml_profit"] for r in sub if r.get("ml_profit") is not None]
        ml_p = round(sum(ml_p_list), 1) if ml_p_list else None
        ml_roi = round(ml_p / (len(ml_p_list) * 100.0) * 100.0, 1) if ml_p_list else None

        sp_sub = [r for r in sub if r.get("spread_hit") is not None]
        sp_h = sum(1 for r in sp_sub if r["spread_hit"] == 1)
        sp_p_list = [r["spread_profit"] for r in sp_sub if r.get("spread_profit") is not None]
        sp_p = round(sum(sp_p_list), 1) if sp_p_list else None

        ou_sub = [r for r in sub if r.get("total_hit") is not None]
        ou_h = sum(1 for r in ou_sub if r["total_hit"] == 1)
        ou_p_list = [r["total_profit"] for r in ou_sub if r.get("total_profit") is not None]
        ou_p = round(sum(ou_p_list), 1) if ou_p_list else None

        bd_h = sum(1 for r in sub if r.get("band_top2_hit"))
        locked_cnt = sum(1 for r in sub if r.get("is_locked"))
        return {
            "total": n,
            "locked_count": locked_cnt,
            "ml_hits": ml_h,
            "ml_acc": round(ml_h / n, 4),
            "ml_profit": ml_p,
            "ml_roi": ml_roi,
            "spread_total": len(sp_sub),
            "spread_hits": sp_h,
            "spread_acc": round(sp_h / len(sp_sub), 4) if sp_sub else None,
            "spread_profit": sp_p,
            "spread_roi": round(sp_p / (len(sp_p_list) * 100.0) * 100.0, 1) if (sp_p_list and sp_p is not None) else None,
            "total_ou_count": len(ou_sub),
            "total_ou_hits": ou_h,
            "total_ou_acc": round(ou_h / len(ou_sub), 4) if ou_sub else None,
            "total_ou_profit": ou_p,
            "total_ou_roi": round(ou_p / (len(ou_p_list) * 100.0) * 100.0, 1) if (ou_p_list and ou_p is not None) else None,
            "band_top2_hits": bd_h,
            "band_top2_acc": round(bd_h / n, 4),
        }

    overall = _agg(reviews)
    greens = [r for r in reviews if r.get("traffic_light") == "GREEN"]
    audit_rows = [r for r in reviews if (r.get("kickoff_bjt") or "")[:10] >= AUDIT_START_DATE]
    beta_rows = [r for r in reviews if (r.get("kickoff_bjt") or "")[:10] < AUDIT_START_DATE]

    def _is_ultra_deep_dog_rev(r: Dict[str, Any]) -> bool:
        sl = r.get("spread_line")
        sp = r.get("spread_pick")
        if sl is None or not sp or abs(float(sl)) < 15.0:
            return False
        mkt_m = -float(sl)
        is_fav = (mkt_m > 0 and sp == "HOME_COVER") or (mkt_m < 0 and sp == "AWAY_COVER")
        return not is_fav

    sp_picks = [
        r for r in reviews
        if r.get("spread_hit") is not None and r.get("traffic_light") != "RED"
        and float(r.get("spread_edge") or 0) >= 2.0 and not _is_ultra_deep_dog_rev(r)
    ]
    ou_picks = [
        r for r in reviews
        if r.get("total_hit") is not None and r.get("traffic_light") != "RED"
        and float(r.get("total_edge") or 0) >= 2.5
    ]
    non_red_rows = [r for r in reviews if r.get("traffic_light") != "RED"]

    rev_by_gid = {r["game_id"]: r for r in reviews}
    snaps = list_parlay_snapshots()
    pr_by_day: Dict[str, List[Dict[str, Any]]] = {}
    tot_map: Dict[str, Dict[str, Any]] = {}
    for day, plist in snaps.items():
        day_out = []
        for sp in plist:
            legs_out = []
            all_done = True
            eff_comb = 1.0
            has_all_leg_odds = True
            for lg in sp.get("legs") or []:
                rv = rev_by_gid.get(lg["game_id"])
                if not rv:
                    all_done = False
                    break
                kind = sp.get("parlay_kind")
                pick_code = lg.get("pick_code")
                line_val = lg.get("line")
                leg_odd = lg.get("pick_odds")
                act_m = int(rv["actual_margin"])
                act_t = int(rv["actual_total"])
                status_leg = "LOSS"

                if kind == "spread":
                    if pick_code and line_val is not None:
                        diff_sp = act_m + float(line_val)
                        if abs(diff_sp) <= 1e-6:
                            status_leg = "PUSH"
                        else:
                            home_cov = diff_sp > 0
                            win_sp = (home_cov and pick_code == "HOME_COVER") or ((not home_cov) and pick_code == "AWAY_COVER")
                            status_leg = "WIN" if win_sp else "LOSS"
                    else:
                        sh = rv.get("spread_hit")
                        status_leg = "PUSH" if sh is None else ("WIN" if sh == 1 else "LOSS")
                elif kind == "total":
                    if pick_code and line_val is not None:
                        diff_ou = act_t - float(line_val)
                        if abs(diff_ou) <= 1e-6:
                            status_leg = "PUSH"
                        else:
                            is_ov = diff_ou > 0
                            win_ou = (is_ov and pick_code == "OVER") or ((not is_ov) and pick_code == "UNDER")
                            status_leg = "WIN" if win_ou else "LOSS"
                    else:
                        th = rv.get("total_hit")
                        status_leg = "PUSH" if th is None else ("WIN" if th == 1 else "LOSS")
                else:
                    if pick_code in ("H", "A"):
                        act_out = "H" if act_m > 0 else "A"
                        status_leg = "WIN" if act_out == pick_code else "LOSS"
                    else:
                        status_leg = "WIN" if bool(rv.get("ml_hit")) else "LOSS"

                if status_leg == "WIN":
                    if leg_odd and float(leg_odd) > 1.0:
                        eff_comb *= float(leg_odd)
                    else:
                        has_all_leg_odds = False
                elif status_leg == "PUSH":
                    eff_comb *= 1.0

                legs_out.append(
                    {
                        "match": lg["match"],
                        "pick": lg["pick_label"],
                        "score": f"{rv['actual_away_score']}-{rv['actual_home_score']}",
                        "hit": status_leg == "WIN",
                        "push": status_leg == "PUSH",
                        "status": status_leg,
                        "conf": lg.get("conf", 0),
                    }
                )
            if not all_done or not legs_out:
                continue
            loss_legs = sum(1 for x in legs_out if x["status"] == "LOSS")
            push_legs = sum(1 for x in legs_out if x["status"] == "PUSH")
            hit_legs = sum(1 for x in legs_out if x["status"] == "WIN")
            is_all_push = push_legs == len(legs_out)
            all_hit = (loss_legs == 0) and (hit_legs > 0)
            comb = round(eff_comb, 2) if (push_legs > 0 and has_all_leg_odds) else sp.get("combined_odds")
            if is_all_push:
                profit = 0.0
            elif comb:
                profit = round((float(comb) - 1.0) * 100.0, 1) if all_hit else -100.0
            else:
                profit = None
            icon = "💎" if "让分" in sp["parlay_name"] else ("🔥" if "大小" in sp["parlay_name"] else "🛡️")
            day_out.append(
                {
                    "name": sp["parlay_name"],
                    "icon": icon,
                    "locked": True,
                    "hit": all_hit,
                    "push": is_all_push,
                    "hit_legs": hit_legs,
                    "push_legs": push_legs,
                    "total_legs": len(legs_out),
                    "miss_legs": loss_legs,
                    "combined_odds": comb,
                    "profit": profit,
                    "legs": legs_out,
                }
            )
            st = tot_map.setdefault(sp["parlay_name"], {"name": sp["parlay_name"], "days": 0, "hits": 0, "misses": 0, "profit": 0.0, "invest": 0.0, "return": 0.0})
            if not is_all_push:
                st["days"] += 1
                if all_hit:
                    st["hits"] += 1
                else:
                    st["misses"] += 1
            if profit is not None and not is_all_push:
                st["invest"] += 100.0
                st["return"] += (100.0 + profit)
                st["profit"] = round(st["profit"] + profit, 1)
        if day_out:
            pr_by_day[day] = day_out

    return {
        **overall,
        "green_total": len(greens),
        "green_hits": sum(1 for r in greens if r.get("ml_hit")),
        "green_acc": round(sum(1 for r in greens if r.get("ml_hit")) / len(greens), 4) if greens else None,
        "spread_elite": (
            lambda plist: {
                "total": len(sp_picks),
                "hits": sum(1 for r in sp_picks if r["spread_hit"] == 1),
                "acc": round(sum(1 for r in sp_picks if r["spread_hit"] == 1) / len(sp_picks), 4),
                "profit": round(sum(plist), 1) if plist else None,
                "roi": round(sum(plist) / (len(plist) * 100.0) * 100.0, 1) if plist else None,
            }
        )([r["spread_profit"] for r in sp_picks if r.get("spread_profit") is not None]) if sp_picks else None,
        "total_elite": (
            lambda plist: {
                "total": len(ou_picks),
                "hits": sum(1 for r in ou_picks if r["total_hit"] == 1),
                "acc": round(sum(1 for r in ou_picks if r["total_hit"] == 1) / len(ou_picks), 4),
                "profit": round(sum(plist), 1) if plist else None,
                "roi": round(sum(plist) / (len(plist) * 100.0) * 100.0, 1) if plist else None,
            }
        )([r["total_profit"] for r in ou_picks if r.get("total_profit") is not None]) if ou_picks else None,
        "non_red_summary": _agg(non_red_rows) if non_red_rows else None,
        "avg_margin_err": round(sum(float(r.get("margin_abs_err") or 0) for r in reviews) / len(reviews), 1),
        "avg_total_err": round(sum(float(r.get("total_abs_err") or 0) for r in reviews) / len(reviews), 1),
        "audit_start_date": AUDIT_START_DATE,
        "audit_end_date": AUDIT_END_DATE,
        "audit_summary": _agg(audit_rows) if audit_rows else None,
        "beta_summary": _agg(beta_rows) if beta_rows else None,
        "parlay_review": {"by_day": pr_by_day, "totals": list(tot_map.values())},
    }
