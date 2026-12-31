"""
CBA 三层量化预测整合引擎（cba-v1.5，完整对齐 NBA v1.5 全部核心标准）
- 第 1 层：CBA 40分钟赛制时间衰减岭回归 + 动态 ELO 双底座
- 第 2 层：密集赛程/跨区飞行/乌鲁木齐魔鬼客场体能 + 人工情报
- 第 3 层：Kambi 三盘赔率走势异动监控 + 市场盘口贝叶斯锚定收缩 + 蚊子肉(<1.35)拦截 + 让分/大小分主推优先
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pandas as pd

from config import MODEL_VERSION, load_manual_intel, load_settings
from data_sources.cba_feeds import fetch_cba_season_history
from data_sources.cba_teams import to_cn_team
from database import get_conn, get_odds_history, now_iso, save_prediction
from engine.cba_model import (
    CBARidgeModel,
    build_cba_injury_notice,
    compute_cba_elo,
    compute_cba_fatigue,
    elo_to_margin,
    project_cba_markets,
)


class CBAEngineCache:
    def __init__(self) -> None:
        self.history_df: Optional[pd.DataFrame] = None
        self.ridge: Optional[CBARidgeModel] = None
        self.elo_map: Dict[str, float] = {}

    def ensure_loaded(self, force_refresh: bool = False) -> None:
        if self.history_df is not None and not force_refresh:
            return
        settings = load_settings()
        self.history_df = fetch_cba_season_history(force_refresh=force_refresh)
        self.ridge = CBARidgeModel(
            xi=float(settings.get("ridge_xi", 0.012)),
            alpha=float(settings.get("ridge_alpha", 4.0)),
        ).fit(self.history_df)
        self.elo_map = compute_cba_elo(self.history_df)


CBA_CACHE = CBAEngineCache()


def analyze_cba_odds_trend(odds_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not odds_history:
        return {
            "has_odds": False,
            "market_prob_home": None,
            "market_prob_away": None,
            "spread_home": None,
            "spread_shift": 0.0,
            "total_line": None,
            "total_shift": 0.0,
            "abnormal_move": False,
            "note": "暂无公开赔率快照（等待开盘），仅按 CBA 实力与旅途体能初判。",
        }
    first, last = odds_history[0], odds_history[-1]
    sp_shift = 0.0
    if first.get("spread_home") is not None and last.get("spread_home") is not None:
        sp_shift = round(float(last["spread_home"]) - float(first["spread_home"]), 1)
    tot_shift = 0.0
    if first.get("over_under_line") is not None and last.get("over_under_line") is not None:
        tot_shift = round(float(last["over_under_line"]) - float(first["over_under_line"]), 1)
    prob_shift = 0.0
    if first.get("home_implied") is not None and last.get("home_implied") is not None:
        prob_shift = round((float(last["home_implied"]) - float(first["home_implied"])) * 100.0, 1)

    # CBA 外援临场不打必引发剧烈跳盘：让分变 >=2.5 分或大小分变 >=4.0 分直接触发异常预警
    abnormal = abs(sp_shift) >= 2.5 or abs(tot_shift) >= 4.0 or abs(prob_shift) >= 7.5
    parts = []
    if last.get("spread_home") is not None:
        sp_val = float(last["spread_home"])
        sp_txt = f"主让{abs(sp_val):.1f}分({sp_val:+.1f})" if sp_val < 0 else (f"主受让{sp_val:.1f}分({sp_val:+.1f})" if sp_val > 0 else "平手盘(0.0)")
        if abs(sp_shift) >= 0.5:
            sp_txt += f"（较初盘变{sp_shift:+.1f}分）"
        parts.append(sp_txt)
    if last.get("over_under_line") is not None:
        ou_txt = f"大小分{last['over_under_line']:.1f}"
        if abs(tot_shift) >= 1.0:
            ou_txt += f"（变{tot_shift:+.1f}）"
        parts.append(ou_txt)
    if abnormal:
        note = "⚠️ 盘口剧烈异动（高度疑似 CBA 外援临场缺阵/轮休或重金介入）：" + " · ".join(parts)
    else:
        note = "盘口走势平稳：" + " · ".join(parts) + f"（Kambi 共 {len(odds_history)} 次快照）"

    return {
        "has_odds": True,
        "latest_captured_at": last.get("captured_at"),
        "home_ml": last.get("home_ml"),
        "away_ml": last.get("away_ml"),
        "market_prob_home": last.get("home_implied"),
        "market_prob_away": last.get("away_implied"),
        "spread_home": last.get("spread_home"),
        "spread_home_odds": last.get("spread_home_odds"),
        "spread_away_odds": last.get("spread_away_odds"),
        "spread_shift": sp_shift,
        "total_line": last.get("over_under_line"),
        "over_odds": last.get("over_odds"),
        "under_odds": last.get("under_odds"),
        "total_shift": tot_shift,
        "abnormal_move": abnormal,
        "note": note,
    }


def apply_market_anchor(
    base_margin: float,
    base_total: float,
    total_delta: float,
    total_pace_adj: float,
    odds_info: Dict[str, Any],
    settings: Dict[str, Any],
    manual_delta: float = 0.0,
) -> tuple[float, float, Dict[str, Any]]:
    """v1.8 强市场盘口分级贝叶斯锚定（去体能重复计入盘口，适配 CBA 40分钟赛制总分区间 136~226）"""
    raw_margin = round(base_margin + total_delta, 2)
    raw_total = round(max(136.0, min(226.0, base_total + total_pace_adj)), 2)

    base_wm = float(settings.get("market_anchor_margin_weight", 0.75))
    deep_wm = float(settings.get("deep_spread_anchor_weight", 0.80))
    ultra_wm = float(settings.get("ultra_deep_spread_anchor_weight", 0.86))
    w_t = float(settings.get("market_anchor_total_weight", 0.75))
    d_scale = float(settings.get("market_anchor_delta_scale", 0.0))
    m_scale = float(settings.get("manual_delta_anchor_scale", 0.50))
    use_blowout = bool(settings.get("blowout_total_adj_enabled", False))

    def _soft_cap(dev: float, threshold: float, tail_slope: float = 0.35) -> float:
        if abs(dev) <= threshold:
            return dev
        sign = 1.0 if dev >= 0 else -1.0
        return sign * (threshold + (abs(dev) - threshold) * tail_slope)

    mkt_margin = None
    applied_margin = False
    used_wm = base_wm
    final_margin = raw_margin
    if odds_info.get("spread_home") is not None:
        mkt_margin = round(-float(odds_info["spread_home"]), 2)
        abs_mkt = abs(mkt_margin)
        used_wm = ultra_wm if abs_mkt >= 15.0 else (deep_wm if abs_mkt >= 10.0 else base_wm)
        pre_margin = (1.0 - used_wm) * base_margin + used_wm * mkt_margin + d_scale * (total_delta - manual_delta) + m_scale * manual_delta
        dev_m = _soft_cap(pre_margin - mkt_margin, threshold=5.5, tail_slope=0.35)
        final_margin = round(mkt_margin + dev_m, 2)
        applied_margin = True
    if abs(final_margin) < 0.05:
        final_margin = 0.0

    # v1.7 默认关闭垃圾时间额外负下拉
    blowout_total_adj = (
        round(-min(1.8, max(0.0, (abs(final_margin) - 14.0) * 0.25)), 2)
        if use_blowout
        else 0.0
    )

    mkt_total = None
    applied_total = False
    final_total = round(max(136.0, min(226.0, raw_total + blowout_total_adj)), 2)
    if odds_info.get("total_line") is not None:
        mkt_total = round(float(odds_info["total_line"]), 2)
        pre_total = (1.0 - w_t) * base_total + w_t * mkt_total + d_scale * total_pace_adj + blowout_total_adj
        dev_t = _soft_cap(pre_total - mkt_total, threshold=7.0, tail_slope=0.35)
        final_total = round(max(136.0, min(226.0, mkt_total + dev_t)), 2)
        applied_total = True

    anchor_info = {
        "applied_margin": applied_margin,
        "applied_total": applied_total,
        "used_margin_weight": used_wm if applied_margin else 0.0,
        "blowout_total_adj": blowout_total_adj,
        "raw_margin": raw_margin,
        "raw_total": raw_total,
        "mkt_margin": mkt_margin,
        "mkt_total": mkt_total,
        "final_margin": final_margin,
        "final_total": final_total,
        "margin_shift": round(final_margin - raw_margin, 2),
        "total_shift": round(final_total - raw_total, 2),
    }
    return final_margin, final_total, anchor_info


def compute_cba_traffic_light(
    prob_home: float,
    final_margin: float,
    odds_info: Dict[str, Any],
    raw_margin: Optional[float] = None,
) -> tuple[str, str]:
    """CBA 三色红绿灯体检：无盘口不给绿灯、盘口突跳熔断红灯、深盘严重反向拦截、蚊子肉低赔提醒"""
    if not odds_info.get("has_odds"):
        return "YELLOW", "🟡 暂无公开赔率对照（待 Kambi 开盘），暂按 CBA 实力与旅途模型初判，不开绿灯。"

    has_spread = odds_info.get("spread_home") is not None
    mkt_margin = -float(odds_info["spread_home"]) if has_spread else None
    margin_gap = abs(final_margin - mkt_margin) if mkt_margin is not None else None
    raw_gap = abs(raw_margin - mkt_margin) if (raw_margin is not None and mkt_margin is not None) else None
    raw_opposite_deep = bool(
        raw_margin is not None
        and mkt_margin is not None
        and abs(mkt_margin) >= 3.5
        and (raw_margin * mkt_margin < 0)
        and raw_gap is not None
        and raw_gap >= 7.5
    )

    mh = odds_info.get("market_prob_home")
    diff_pct = abs(prob_home - float(mh)) * 100.0 if mh is not None else None
    opposite = False
    if mh is not None:
        model_fav = "H" if prob_home >= 0.5 else "A"
        mkt_fav = "H" if float(mh) >= 0.5 else "A"
        opposite = (model_fav != mkt_fav) and (abs(prob_home - 0.5) >= 0.05) and (abs(float(mh) - 0.5) >= 0.05)

    rec_ml = "H" if prob_home >= 0.5 else "A"
    rec_ml_odds = odds_info.get("home_ml") if rec_ml == "H" else odds_info.get("away_ml")
    # 特深盘单边缺失赔率（例如 23.5 深盘庄家不开主胜独赢赔率）也视为极低赔蚊子肉
    deep_fav_low = bool(
        (rec_ml_odds is not None and float(rec_ml_odds) < 1.35)
        or (rec_ml_odds is None and mkt_margin is not None and abs(mkt_margin) >= 12.0)
    )
    low_odds_warn = (
        f"（⚠️独赢属低赔蚊子肉{f' @{float(rec_ml_odds):.2f}' if rec_ml_odds else ''}，严禁单买独赢，请专注让分/大小分）"
        if deep_fav_low
        else ""
    )

    if opposite and diff_pct is not None and diff_pct >= 12.0:
        return "RED", f"⚠️ 看法严重打架！模型与机构主推胜负正好相反（概率差 {diff_pct:.1f}%），严防外援临场变阵，建议跳过。"
    if raw_opposite_deep and raw_gap is not None and raw_gap >= 9.5:
        return "RED", f"⚠️ 原始基本面与机构深盘严重对立（锚定前差 {raw_gap:.1f} 分），高度疑似外援缺阵或战意暗雷，建议跳过。"
    if odds_info.get("abnormal_move"):
        return "RED", f"⚠️ 临场盘口剧烈异动（让分变 {odds_info['spread_shift']:+.1f} 分），CBA 极可能是外援缺阵信号，建议跳过！"
    if not has_spread:
        return "YELLOW", "🟡 尚未开出完整让分盘，暂不给绿灯稳胆，等待开盘补齐。"
    raw_opposite_mid = bool(
        raw_margin is not None
        and mkt_margin is not None
        and (raw_margin * mkt_margin < 0)
        and raw_gap is not None
        and raw_gap >= 5.0
    )
    if raw_opposite_deep and raw_gap is not None:
        return "YELLOW", f"🟡 原始基本面与机构让分分歧较大（锚定前差 {raw_gap:.1f} 分），已按盘口校准，优先看受让/大小分。{low_odds_warn}"
    if raw_opposite_mid and raw_gap is not None:
        return "YELLOW", f"🟡 原始基本面与机构看好方向相反（锚定前差 {raw_gap:.1f} 分），已按盘口居中校准，优先看让分/大小分。{low_odds_warn}"
    if opposite and diff_pct is not None:
        return "YELLOW", f"🟡 模型与机构在焦灼局存在轻度分歧（概率差 {diff_pct:.1f}%），优先看让分/大小分。"
    if diff_pct is not None and diff_pct >= 15.0:
        return "YELLOW", f"🟡 方向一致但胜率差偏大（差 {diff_pct:.1f}%），降档黄灯防外援变阵陷阱。{low_odds_warn}"
    if margin_gap is not None and margin_gap >= 5.5:
        return "YELLOW", f"🟡 方向一致，但模型分差与让分盘相差 {margin_gap:.1f} 分，警惕临场外援出战变动。{low_odds_warn}"
    dp_str = f"胜率差 {diff_pct:.1f}%，" if diff_pct is not None else ""
    return "GREEN", f"🟢 模型与 Kambi 盘口共识（{dp_str}让分盘差 {margin_gap:.1f} 分），盘口平稳无异动。{low_odds_warn}"


def compute_cba_confidence(pred: Dict[str, Any], rec_ml_odds: Optional[float] = None) -> Dict[str, Any]:
    """CBA v1.5 挤干水分把握度评分（盘口精选优先 + 严控 <1.35 蚊子肉独赢）"""
    ph = float(pred["prob_home"])
    pa = float(pred["prob_away"])
    rec = pred["recommended_ml"]
    rec_p = ph if rec == "H" else pa
    mh = pred.get("market_prob_home")
    ma = pred.get("market_prob_away")
    mkt_p = (float(mh) if rec == "H" else float(ma)) if (mh is not None and ma is not None) else None

    if rec_ml_odds is None:
        raw_od = pred.get("rec_ml_odds")
        if raw_od is not None:
            try:
                rec_ml_odds = float(raw_od)
            except Exception:
                rec_ml_odds = None

    eff_p = min(rec_p, 0.5 * rec_p + 0.5 * mkt_p) if mkt_p is not None else rec_p
    s_prob = min(52.0, max(0.0, (eff_p - 0.50) / 0.36 * 52.0))
    s_margin = min(18.0, abs(float(pred.get("final_margin") or 0.0)) / 12.0 * 18.0)
    light = pred.get("traffic_light") or "YELLOW"
    s_light = 22.0 if light == "GREEN" else (8.0 if light == "YELLOW" else -18.0)

    s_data = 0.0
    if mkt_p is not None:
        s_data += 3.0
    if pred.get("spread_line") is not None:
        s_data += 3.0
    if pred.get("total_line") is not None:
        s_data += 2.0

    raw = s_prob + s_margin + s_light + s_data
    if mkt_p is not None:
        if mkt_p < 0.60:
            raw = min(raw, 65.0)
        elif mkt_p < 0.70:
            raw = min(raw, 74.0)
    elif pred.get("spread_line") is None:
        raw = min(raw, 64.0)
    if light == "RED":
        raw = min(raw, 35.0)

    sp_line_abs = abs(float(pred["spread_line"])) if pred.get("spread_line") is not None else 0.0
    is_ml_low_odds = bool(
        (rec_ml_odds is not None and float(rec_ml_odds) < 1.35)
        or (rec_ml_odds is None and ((mkt_p is not None and mkt_p >= 0.74) or sp_line_abs >= 12.0))
    )

    sp_edge = float(pred.get("spread_edge") or 0.0)
    ou_edge = float(pred.get("total_edge") or 0.0)
    sp_line_val = float(pred["spread_line"]) if pred.get("spread_line") is not None else None
    sp_pick_val = pred.get("spread_pick")
    inj_obj = pred.get("injuries")
    if isinstance(inj_obj, str):
        try:
            inj_obj = json.loads(inj_obj)
        except Exception:
            inj_obj = {}
    elif not isinstance(inj_obj, dict):
        raw_ij = pred.get("injuries_json")
        if raw_ij:
            try:
                inj_obj = json.loads(raw_ij) if isinstance(raw_ij, str) else raw_ij
            except Exception:
                inj_obj = {}
        else:
            inj_obj = {}

    _cfg = load_settings()
    base_sp_min = float(_cfg.get("spread_min_edge", 2.5))
    total_min_edge = float(_cfg.get("total_min_edge", 4.0))
    is_spread_dog = False
    is_ultra_deep_dog = False
    spread_min_edge = base_sp_min
    if sp_line_val is not None and sp_pick_val:
        mkt_m_val = -sp_line_val
        is_fav_pick = (mkt_m_val > 0 and sp_pick_val == "HOME_COVER") or (mkt_m_val < 0 and sp_pick_val == "AWAY_COVER")
        is_spread_dog = (abs(mkt_m_val) > 1e-6) and (not is_fav_pick)
        if abs(mkt_m_val) >= 15.0 and is_spread_dog:
            is_ultra_deep_dog = True
        anch_meta = (inj_obj or {}).get("market_anchor") or {}
        raw_m_val = anch_meta.get("raw_margin")
        if raw_m_val is not None and (float(raw_m_val) * mkt_m_val < 0) and abs(float(raw_m_val) - mkt_m_val) >= 4.0 and is_spread_dog:
            spread_min_edge = max(base_sp_min + 0.5, 3.0)

    is_spread_play = bool(light != "RED" and sp_pick_val and (not is_ultra_deep_dog) and sp_edge >= spread_min_edge)
    is_total_play = bool(light != "RED" and pred.get("total_pick") and ou_edge >= total_min_edge)

    if is_ml_low_odds and not (is_spread_play or is_total_play):
        raw = min(raw, 62.0)

    score = round(max(5.0, min(98.0, raw)), 1)
    is_ml_banker = bool(
        light == "GREEN"
        and not is_ml_low_odds
        and score >= 68.0
        and abs(float(pred.get("final_margin") or 0.0)) >= 4.5
        and (rec_ml_odds is not None and 1.35 <= float(rec_ml_odds) <= 1.85)
    )

    if light == "RED":
        primary_market = "SKIP"
    elif is_spread_play and is_total_play:
        primary_market = "SPREAD" if (sp_edge / 2.0) >= (ou_edge / 2.5) else "TOTAL"
    elif is_spread_play:
        primary_market = "SPREAD"
    elif is_total_play:
        primary_market = "TOTAL"
    elif is_ml_banker or (not is_ml_low_odds and score >= 63.0):
        primary_market = "ML"
    elif pred.get("spread_pick"):
        primary_market = "SPREAD"
    elif pred.get("total_pick"):
        primary_market = "TOTAL"
    else:
        primary_market = "ML"

    if light == "RED":
        stars, tier = "⭐", "🔴 高危分歧/异动（建议跳过）"
        advice = "⚠️ 盘口跳盘或看法严重打架，严禁盲目入手或塞进串子。"
    elif is_spread_play or is_total_play:
        stars = "⭐⭐⭐⭐⭐" if light == "GREEN" else "⭐⭐⭐⭐"
        pick_nm = "让分精选" if primary_market == "SPREAD" else "大小分精选"
        tier = f"💎 {pick_nm}主推"
        if is_ml_low_odds:
            advice = f"💎 重点主攻【{pick_nm}】！独赢属低赔蚊子肉严禁单买。"
        else:
            advice = f"💎 模型相对盘口存在明显分差优势，优先主攻【{pick_nm}】。"
    elif is_ml_low_odds:
        stars, tier = "⭐⭐", "⚠️ 低赔蚊子肉（勿单买独赢）"
        advice = "⚠️ 独赢赔率过低（<1.35），爆冷一次需连中 5 场回本；严禁单买独赢，仅参考让分/大小分。"
    elif is_ml_banker and score >= 75:
        stars, tier = "⭐⭐⭐⭐⭐", "🛡️ 价值稳胆独赢(≥1.35)"
        advice = "✅ 赔率合理（≥1.35）且模型与盘口共识，可结合让分盘主攻。"
    elif score >= 63:
        stars, tier = "⭐⭐⭐⭐", "🔥 强势主攻档"
        advice = "👍 方向清晰、具备博弈性价比，优先参考让分或大小分。"
    else:
        stars, tier = "⭐⭐", "⚖️ 焦灼博弈局（轻仓/观望）"
        advice = "⚖️ 双方胶着且暂无突出盘口优势，不建议硬凑串子。"

    rank_score = score
    if light == "RED":
        rank_score = min(rank_score, 25.0)
    else:
        if is_spread_play:
            rank_score += 24.0 + min(12.0, sp_edge * 2.0)
        if is_total_play:
            rank_score += 18.0 + min(10.0, ou_edge * 1.2)
        if is_ml_banker:
            rank_score += 15.0
        if light == "GREEN":
            rank_score += 6.0
        if is_ml_low_odds and not (is_spread_play or is_total_play):
            rank_score -= 10.0

    return {
        "score": score,
        "rank_score": round(rank_score, 1),
        "stars": stars,
        "tier": tier,
        "play_advice": advice,
        "primary_market": primary_market,
        "is_spread_play": is_spread_play,
        "is_total_play": is_total_play,
        "is_spread_dog": is_spread_dog,
        "is_ultra_deep_dog": is_ultra_deep_dog,
        "spread_min_edge": spread_min_edge,
        "is_ml_banker": is_ml_banker,
        "is_ml_low_odds": is_ml_low_odds,
        "rec_ml_odds": round(float(rec_ml_odds), 2) if rec_ml_odds is not None else None,
    }


def _merge_recent_db_finished(base_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    rows_out: Dict[str, Dict[str, Any]] = {}
    if base_df is not None and not base_df.empty:
        for _, r in base_df.iterrows():
            gid = str(r.get("GameId") or f"{r.get('Date')}_{r.get('HomeAbbr')}_{r.get('AwayAbbr')}")
            rows_out[gid] = {
                "GameId": gid,
                "Date": str(r.get("Date"))[:10],
                "KickoffUTC": str(r.get("KickoffUTC") or f"{str(r.get('Date'))[:10]}T11:35:00Z"),
                "ScheduleType": int(r.get("ScheduleType", 1)),
                "HomeAbbr": str(r.get("HomeAbbr")),
                "AwayAbbr": str(r.get("AwayAbbr")),
                "HomeScore": int(r.get("HomeScore", 0)),
                "AwayScore": int(r.get("AwayScore", 0)),
            }
    try:
        with get_conn() as conn:
            db_rows = conn.execute(
                """
                SELECT game_id, kickoff_utc, home_abbr, away_abbr, home_score, away_score
                FROM games
                WHERE status = 'FINISHED' AND home_score IS NOT NULL AND away_score IS NOT NULL
                  AND home_abbr != 'UNK' AND away_abbr != 'UNK'
                ORDER BY kickoff_utc DESC LIMIT 120
                """
            ).fetchall()
        for r in db_rows:
            rows_out[r["game_id"]] = {
                "GameId": r["game_id"],
                "Date": str(r["kickoff_utc"])[:10],
                "KickoffUTC": str(r["kickoff_utc"]),
                "ScheduleType": 1,
                "HomeAbbr": str(r["home_abbr"]),
                "AwayAbbr": str(r["away_abbr"]),
                "HomeScore": int(r["home_score"]),
                "AwayScore": int(r["away_score"]),
            }
    except Exception:
        pass
    if not rows_out:
        return pd.DataFrame(columns=["GameId", "Date", "KickoffUTC", "ScheduleType", "HomeAbbr", "AwayAbbr", "HomeScore", "AwayScore"])
    df = pd.DataFrame(list(rows_out.values()))
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("KickoffUTC").reset_index(drop=True)


def _format_non_tie_score(away_pts: float, home_pts: float, rec_ml: str) -> tuple[int, int]:
    a = int(round(away_pts))
    h = int(round(home_pts))
    if a == h:
        raw_sum = away_pts + home_pts
        if rec_ml == "H":
            if abs((h + a - 1) - raw_sum) <= abs((h + a + 1) - raw_sum):
                a -= 1
            else:
                h += 1
        else:
            if abs((h + a - 1) - raw_sum) <= abs((h + a + 1) - raw_sum):
                h -= 1
            else:
                a += 1
    return a, h


def predict_cba_game(
    game: Dict[str, Any],
    ai_intel_items: Optional[List[Dict[str, Any]]] = None,
    stage: str = "PREMATCH",
    lock: bool = False,
) -> Dict[str, Any]:
    CBA_CACHE.ensure_loaded()
    settings = load_settings()

    gid = game["game_id"]
    h_ab = game["home_abbr"]
    a_ab = game["away_abbr"]

    r_h_pts, r_a_pts = (91.5, 88.5)
    if CBA_CACHE.ridge and CBA_CACHE.ridge.is_fitted:
        r_h_pts, r_a_pts = CBA_CACHE.ridge.predict_scores(h_ab, a_ab)
    r_margin = r_h_pts - r_a_pts
    r_total = r_h_pts + r_a_pts

    h_elo = CBA_CACHE.elo_map.get(h_ab, 1500.0)
    a_elo = CBA_CACHE.elo_map.get(a_ab, 1500.0)
    elo_m = elo_to_margin(h_elo, a_elo)

    elo_w = float(settings.get("elo_blend_weight", 0.25))
    debias_m = float(settings.get("margin_debias_scale", 1.22))
    drift_w = float(settings.get("recent_total_drift_weight", 0.50))
    rec_drift = float(getattr(CBA_CACHE.ridge, "recent_total_drift", 0.0)) if CBA_CACHE.ridge else 0.0

    raw_base_margin = (1.0 - elo_w) * r_margin + elo_w * elo_m
    base_margin = round(raw_base_margin * debias_m, 2)
    base_total = round(r_total + drift_w * rec_drift, 2)
    base_h_pts = round(0.5 * (base_total + base_margin), 2)
    base_a_pts = round(0.5 * (base_total - base_margin), 2)

    fatigue_df = _merge_recent_db_finished(CBA_CACHE.history_df)
    fatigue = compute_cba_fatigue(
        h_ab, a_ab, game["kickoff_utc"], fatigue_df,
        b2b_away_pen=float(settings.get("b2b_away_penalty", 2.2)),
        b2b_home_pen=float(settings.get("b2b_home_penalty", 1.2)),
        altitude_pen=float(settings.get("altitude_penalty", 1.4)),
    )
    injuries = build_cba_injury_notice()
    manual_items = ai_intel_items if ai_intel_items is not None else load_manual_intel(gid)
    manual_delta = round(max(-6.0, min(6.0, sum(float(x.get("margin_delta") or 0.0) for x in manual_items))), 2)

    total_delta = round(max(-8.0, min(8.0, fatigue["fatigue_delta"] + manual_delta)), 2)
    pace_scale = float(settings.get("total_pace_adj_scale", 0.0))
    total_pace_adj = round(pace_scale * (-0.45 * (fatigue.get("home_penalty", 0.0) + fatigue.get("away_penalty", 0.0))), 2)

    odds_hist = get_odds_history(gid, before_utc=game.get("kickoff_utc"))
    odds_info = analyze_cba_odds_trend(odds_hist)

    final_margin, final_total, anchor_info = apply_market_anchor(
        base_margin, base_total, total_delta, total_pace_adj, odds_info, settings, manual_delta=manual_delta
    )
    final_h_pts = round(0.5 * (final_total + final_margin), 1)
    final_a_pts = round(0.5 * (final_total - final_margin), 1)

    proj = project_cba_markets(
        final_h_pts,
        final_a_pts,
        margin_std=float(settings.get("margin_std", 12.8)),
        total_std=float(settings.get("total_std", 15.5)),
        spread_home=odds_info.get("spread_home"),
        total_line=odds_info.get("total_line"),
    )

    light, light_note = compute_cba_traffic_light(
        proj["prob_home"], final_margin, odds_info, raw_margin=anchor_info["raw_margin"]
    )

    ev_items = []
    rec_ml = proj["recommended_ml"]
    rec_ml_prob = proj["prob_home"] if rec_ml == "H" else proj["prob_away"]
    rec_ml_odds = odds_info.get("home_ml") if rec_ml == "H" else odds_info.get("away_ml")
    min_ml_od = float(settings.get("ml_min_value_odds", 1.35))
    if rec_ml_odds and float(rec_ml_odds) >= min_ml_od:
        ev_ml = round((rec_ml_prob * float(rec_ml_odds) - 1.0) * 100.0, 1)
        if ev_ml >= 3.0 and rec_ml_prob >= 0.45:
            ev_items.append({"market": "独赢", "label": f"{'主胜' if rec_ml=='H' else '客胜'} @{rec_ml_odds:.2f}", "ev_pct": ev_ml})
    if proj["spread_pick"] and proj["spread_prob"]:
        sp_odds = odds_info.get("spread_home_odds") if proj["spread_pick"] == "HOME_COVER" else odds_info.get("spread_away_odds")
        if sp_odds and float(sp_odds) > 1.05:
            ev_sp = round((proj["spread_prob"] * float(sp_odds) - 1.0) * 100.0, 1)
            if ev_sp >= 3.0 and (proj["spread_edge"] or 0.0) >= float(settings.get("spread_min_edge", 2.5)):
                sp_zh = f"{to_cn_team(h_ab)}{proj['spread_line']:+.1f}" if proj["spread_pick"] == "HOME_COVER" else f"{to_cn_team(a_ab)}{-proj['spread_line']:+.1f}"
                ev_items.append({"market": "让分", "label": f"{sp_zh} @{float(sp_odds):.2f}", "ev_pct": ev_sp})
    if proj["total_pick"] and proj["total_prob"]:
        ou_odds = odds_info.get("over_odds") if proj["total_pick"] == "OVER" else odds_info.get("under_odds")
        if ou_odds and float(ou_odds) > 1.05:
            ev_ou = round((proj["total_prob"] * float(ou_odds) - 1.0) * 100.0, 1)
            if ev_ou >= 3.0 and (proj["total_edge"] or 0.0) >= float(settings.get("total_min_edge", 4.0)):
                ou_zh = f"大分(>{proj['total_line']})" if proj["total_pick"] == "OVER" else f"小分(<{proj['total_line']})"
                ev_items.append({"market": "大小分", "label": f"{ou_zh} @{float(ou_odds):.2f}", "ev_pct": ev_ou})
    ev_items.sort(key=lambda x: x["ev_pct"], reverse=True)
    value_ev = {"items": ev_items, "best_value": ev_items[0] if ev_items else None}

    temp_pred = {
        "prob_home": proj["prob_home"],
        "prob_away": proj["prob_away"],
        "recommended_ml": rec_ml,
        "final_margin": final_margin,
        "market_prob_home": odds_info.get("market_prob_home"),
        "market_prob_away": odds_info.get("market_prob_away"),
        "traffic_light": light,
        "spread_line": proj["spread_line"],
        "spread_pick": proj["spread_pick"],
        "spread_edge": proj["spread_edge"],
        "total_line": proj["total_line"],
        "total_pick": proj["total_pick"],
        "total_edge": proj["total_edge"],
        "injuries": {**injuries, "market_anchor": anchor_info},
        "rec_ml_odds": rec_ml_odds,
    }
    conf = compute_cba_confidence(temp_pred, rec_ml_odds=rec_ml_odds)

    all_intel = list(manual_items)
    if abs(fatigue["fatigue_delta"]) >= 0.5:
        all_intel.append({"category": "fixture_fatigue", "margin_delta": fatigue["fatigue_delta"], "reason": fatigue["summary"], "source_name": "CBA体能旅途引擎"})

    h_cn, a_cn = game["home_team_cn"], game["away_team_cn"]
    ml_zh = f"{h_cn}胜" if rec_ml == "H" else f"{a_cn}胜"
    disp_a, disp_h = _format_non_tie_score(final_a_pts, final_h_pts, rec_ml)
    summary_text = (
        f"预计比分 {a_cn}(客) {disp_a}:{disp_h} {h_cn}(主)（主净胜{final_margin:+.1f} / 总分{final_total:.1f}）| "
        f"独赢 {ml_zh}（{rec_ml_prob*100:.1f}%）| 把握 {conf['score']:.0f}分 {conf['tier']}"
    )

    rec_payload = {
        "game_id": gid,
        "stage": stage,
        "is_locked": 1 if lock else 0,
        "model_version": MODEL_VERSION,
        "created_at": now_iso(),
        "base_home_pts": base_h_pts,
        "base_away_pts": base_a_pts,
        "base_margin": base_margin,
        "base_total": base_total,
        "fatigue_delta": fatigue["fatigue_delta"],
        "injury_delta": 0.0,
        "manual_delta": manual_delta,
        "final_home_pts": final_h_pts,
        "final_away_pts": final_a_pts,
        "final_margin": final_margin,
        "final_total": final_total,
        "prob_home": proj["prob_home"],
        "prob_away": proj["prob_away"],
        "recommended_ml": rec_ml,
        "spread_line": proj["spread_line"],
        "spread_pick": proj["spread_pick"],
        "spread_prob": proj["spread_prob"],
        "spread_edge": proj["spread_edge"],
        "total_line": proj["total_line"],
        "total_pick": proj["total_pick"],
        "total_prob": proj["total_prob"],
        "total_edge": proj["total_edge"],
        "margin_bands_json": json.dumps(proj["top_margin_bands"], ensure_ascii=False),
        "market_prob_home": odds_info.get("market_prob_home"),
        "market_prob_away": odds_info.get("market_prob_away"),
        "traffic_light": light,
        "traffic_note": light_note,
        "odds_trend_note": odds_info["note"],
        "confidence_score": conf["score"],
        "confidence_tier": conf["tier"],
        "intel_items_json": json.dumps(all_intel, ensure_ascii=False),
        "fatigue_json": json.dumps(fatigue, ensure_ascii=False),
        "injuries_json": json.dumps(
            {
                **injuries,
                "odds_captured_at": odds_info.get("latest_captured_at"),
                "market_anchor": anchor_info,
            },
            ensure_ascii=False,
        ),
        "value_ev_json": json.dumps(value_ev, ensure_ascii=False),
        "summary_text": summary_text,
        "pushed_feishu": 0,
    }
    pid = save_prediction(rec_payload)
    return {**rec_payload, "id": pid, "confidence": conf, "top_margin_bands": proj["top_margin_bands"]}
