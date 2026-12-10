"""
CBA 专属核心数学模型引擎（严格按 CBA 40 分钟 FIBA 赛制校准，场均总分 ~180 分！）
1. 时间衰减加权岭回归攻防模型（CBARidgeModel）
2. FiveThirtyEight 风格 CBA 实时 ELO（带净胜分 MOV 乘数）
3. CBA 专属密集赛程 / 跨区长途飞行 / 乌鲁木齐魔鬼主场体能引擎
4. CBA 诚实伤病状态声明（不伪造“全员健康”，明牌由临场盘口异动熔断 + GPT外援风控官兜底）
5. 正态分布解析推算：胜负独赢、让分盘(ATS)、大小分(O/U) 与 12 档胜分差区间
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from data_sources.cba_teams import flight_distance_km, is_tough_road_home, to_cn_team


class CBARidgeModel:
    """时间衰减加权岭回归 CBA 攻防得分预测模型（40 分钟赛制）"""

    def __init__(self, xi: float = 0.012, alpha: float = 4.0) -> None:
        self.xi = xi
        self.alpha = alpha
        self.is_fitted = False
        self.base_pts: float = 90.0
        self.home_adv: float = 3.0
        self.recent_total_drift: float = 0.0
        self.off_rating: Dict[str, float] = {}
        self.def_rating: Dict[str, float] = {}
        self.teams: List[str] = []

    def fit(self, df: pd.DataFrame, ref_date: Optional[pd.Timestamp] = None) -> "CBARidgeModel":
        if df.empty or len(df) < 20:
            return self
        data = df.dropna(subset=["HomeAbbr", "AwayAbbr", "HomeScore", "AwayScore", "Date"]).copy()
        if len(data) < 20:
            return self

        teams = sorted(set(data["HomeAbbr"]).union(set(data["AwayAbbr"])))
        t2i = {t: i for i, t in enumerate(teams)}
        n_t = len(teams)
        n_g = len(data)

        ref = ref_date if ref_date is not None else data["Date"].max()
        days_ago = np.clip((ref - data["Date"]).dt.days.to_numpy(dtype=float), 0.0, 365.0)
        weights = np.exp(-self.xi * days_ago)
        # 常规赛权重 1.0，俱乐部杯/季前赛降权至 0.55（参考练兵信息但不压过常规赛）
        if "ScheduleType" in data.columns:
            st_w = np.where(data["ScheduleType"].to_numpy(dtype=int) == 1, 1.0, 0.55)
            weights = weights * st_w

        n_cols = 2 + 2 * n_t
        X = np.zeros((2 * n_g, n_cols), dtype=float)
        y = np.zeros(2 * n_g, dtype=float)
        w = np.zeros(2 * n_g, dtype=float)

        h_idx = data["HomeAbbr"].map(t2i).to_numpy(dtype=int)
        a_idx = data["AwayAbbr"].map(t2i).to_numpy(dtype=int)
        hs = data["HomeScore"].to_numpy(dtype=float)
        as_ = data["AwayScore"].to_numpy(dtype=float)

        rows_h = np.arange(0, 2 * n_g, 2)
        rows_a = np.arange(1, 2 * n_g, 2)

        X[rows_h, 0] = 1.0
        X[rows_h, 1] = 1.0
        X[rows_h, 2 + h_idx] = 1.0
        X[rows_h, 2 + n_t + a_idx] = 1.0
        y[rows_h] = hs
        w[rows_h] = weights

        X[rows_a, 0] = 1.0
        X[rows_a, 1] = -1.0
        X[rows_a, 2 + a_idx] = 1.0
        X[rows_a, 2 + n_t + h_idx] = 1.0
        y[rows_a] = as_
        w[rows_a] = weights

        reg = np.zeros((n_cols, n_cols), dtype=float)
        for j in range(2, n_cols):
            reg[j, j] = self.alpha

        Xw = X * w[:, None]
        A = Xw.T @ X + reg
        b = Xw.T @ y

        try:
            theta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(A, b, rcond=None)[0]

        off_raw = theta[2 : 2 + n_t]
        def_raw = theta[2 + n_t : 2 + 2 * n_t]
        off_mean = float(off_raw.mean())
        def_mean = float(def_raw.mean())
        self.base_pts = float(theta[0] + off_mean + def_mean)
        self.home_adv = float(np.clip(2.0 * theta[1], 0.8, 6.5))
        self.teams = teams
        self.off_rating = {t: round(float(off_raw[i] - off_mean), 3) for i, t in enumerate(teams)}
        self.def_rating = {t: round(float(def_raw[i] - def_mean), 3) for i, t in enumerate(teams)}
        rec14 = data[data["Date"] >= (ref - pd.Timedelta(days=14))]
        if len(rec14) >= 12:
            rec14_tot = float((rec14["HomeScore"] + rec14["AwayScore"]).mean())
            self.recent_total_drift = round(float(np.clip(rec14_tot - 2.0 * self.base_pts, -4.0, 4.0)), 2)
        else:
            self.recent_total_drift = 0.0
        self.is_fitted = True
        return self

    def predict_scores(self, home_abbr: str, away_abbr: str) -> Tuple[float, float]:
        h_off = self.off_rating.get(home_abbr, 0.0)
        h_def = self.def_rating.get(home_abbr, 0.0)
        a_off = self.off_rating.get(away_abbr, 0.0)
        a_def = self.def_rating.get(away_abbr, 0.0)

        h_pts = self.base_pts + 0.5 * self.home_adv + h_off + a_def
        a_pts = self.base_pts - 0.5 * self.home_adv + a_off + h_def
        h_pts = float(np.clip(h_pts, 62.0, 125.0))
        a_pts = float(np.clip(a_pts, 62.0, 125.0))
        return round(h_pts, 2), round(a_pts, 2)


def compute_cba_elo(
    df: pd.DataFrame,
    k_factor: float = 22.0,
    home_adv_elo: float = 82.0,
) -> Dict[str, float]:
    """FiveThirtyEight 风格 CBA 动态 ELO（CBA 主场红利显著，约 82 ELO ≈ 3.0 分）"""
    if df.empty:
        return {}
    ratings: Dict[str, float] = {}
    ordered = df.sort_values("KickoffUTC" if "KickoffUTC" in df.columns else "Date")
    for _, row in ordered.iterrows():
        h = str(row["HomeAbbr"])
        a = str(row["AwayAbbr"])
        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)
        hs = int(row["HomeScore"])
        as_ = int(row["AwayScore"])
        if hs == as_:
            continue
        stype = int(row.get("ScheduleType", 1)) if "ScheduleType" in row else 1
        k_eff = k_factor if stype == 1 else k_factor * 0.55

        elo_diff_h = (rh + home_adv_elo) - ra
        exp_h = 1.0 / (1.0 + 10.0 ** (-elo_diff_h / 400.0))
        actual_h = 1.0 if hs > as_ else 0.0

        mov = abs(hs - as_)
        winner_diff = elo_diff_h if hs > as_ else -elo_diff_h
        mov_mult = ((mov + 3.0) ** 0.8) / (7.5 + 0.006 * max(-200.0, winner_diff))
        delta = k_eff * mov_mult * (actual_h - exp_h)

        ratings[h] = rh + delta
        ratings[a] = ra - delta

    return {k: round(v, 1) for k, v in ratings.items()}


def elo_to_margin(home_elo: float, away_elo: float, home_adv_elo: float = 82.0) -> float:
    return round(((home_elo + home_adv_elo) - away_elo) / 27.0, 2)


def compute_cba_fatigue(
    home_abbr: str,
    away_abbr: str,
    kickoff_utc: str,
    history_df: pd.DataFrame,
    b2b_away_pen: float = 2.2,
    b2b_home_pen: float = 1.2,
    altitude_pen: float = 1.4,
) -> Dict[str, Any]:
    """CBA 专属体能与长途旅途差（正值利好主队、负值利好客队）"""
    try:
        kdt = datetime.fromisoformat(kickoff_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return {"fatigue_delta": 0.0, "home_b2b": False, "away_b2b": False, "summary": "开球时间异常，体能修正为0"}

    def _team_load(abbr: str) -> Dict[str, Any]:
        if history_df.empty:
            return {"rest_days": None, "g4d": 0, "g6d": 0, "b2b": False, "last_venue_abbr": None, "road_streak": 0}
        sub = history_df[(history_df["HomeAbbr"] == abbr) | (history_df["AwayAbbr"] == abbr)].copy()
        past = []
        for _, r in sub.iterrows():
            try:
                raw_ts = str(r.get("KickoffUTC") or r.get("Date"))
                if len(raw_ts) == 10:
                    raw_ts += "T11:35:00Z"
                mdt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone(timezone.utc)
                diff_h = (kdt - mdt).total_seconds() / 3600.0
                if 6.0 < diff_h <= 240.0:
                    past.append((mdt, diff_h / 24.0, str(r["HomeAbbr"]), str(r["AwayAbbr"]) == abbr))
            except Exception:
                continue
        if not past:
            return {"rest_days": None, "g4d": 0, "g6d": 0, "b2b": False, "last_venue_abbr": None, "road_streak": 0}
        past.sort(key=lambda x: x[0])
        _, rest_d, last_venue, _ = past[-1]
        g4d = sum(1 for x in past if x[1] <= 3.6)
        g6d = sum(1 for x in past if x[1] <= 5.6)
        road_streak = 0
        for x in reversed(past):
            if x[3]:
                road_streak += 1
            else:
                break
        return {
            "rest_days": round(rest_d, 1),
            "g4d": g4d,
            "g6d": g6d,
            "b2b": rest_d <= 1.35,
            "last_venue_abbr": last_venue,
            "road_streak": road_streak,
        }

    hl = _team_load(home_abbr)
    al = _team_load(away_abbr)

    h_pen = 0.0
    a_pen = 0.0
    notes: List[str] = []

    if hl["b2b"]:
        h_pen += b2b_home_pen
        notes.append(f"主队{to_cn_team(home_abbr)}背靠背(-{b2b_home_pen:.1f}分)")
    elif hl["g4d"] >= 2:
        h_pen += 0.9
        notes.append("主队4天3战密集赛程(-0.9分)")
    if hl["g6d"] >= 3:
        h_pen += 0.7
        notes.append("主队6天4战体能承压(-0.7分)")

    if al["b2b"]:
        a_pen += b2b_away_pen
        notes.append(f"客队{to_cn_team(away_abbr)}客场背靠背(-{b2b_away_pen:.1f}分)")
    elif al["g4d"] >= 2:
        a_pen += 1.0
        notes.append("客队4天3战密集客旅(-1.0分)")
    if al["g6d"] >= 3:
        a_pen += 0.8
        notes.append("客队6天4战体能透支(-0.8分)")
    if al["road_streak"] >= 3:
        a_pen += 0.7
        notes.append(f"客队连续{al['road_streak']}场客场(-0.7分)")

    # CBA 超远跨区飞行与乌鲁木齐魔鬼客场
    prev_loc = al["last_venue_abbr"] or away_abbr
    dist = flight_distance_km(prev_loc, home_abbr)
    if dist >= 2200.0 and (al["rest_days"] is None or al["rest_days"] <= 2.5):
        a_pen += 0.7
        notes.append(f"客队跨区长途飞行{int(dist)}公里(-0.7分)")

    tough = is_tough_road_home(home_abbr)
    if tough and (al["b2b"] or dist >= 2200.0 or al["road_streak"] >= 2):
        a_pen += altitude_pen
        notes.append(f"客队远征{tough}(-{altitude_pen:.1f}分)")

    delta = round(max(-4.0, min(4.0, a_pen - h_pen)), 2)
    h_txt = f"休{hl['rest_days']}天" if hl["rest_days"] is not None else "休整充足"
    a_txt = f"休{al['rest_days']}天" if al["rest_days"] is not None else "休整充足"
    summary = f"主队{h_txt}{'·背靠背' if hl['b2b'] else ''} vs 客队{a_txt}{'·背靠背' if al['b2b'] else ''}"
    if notes:
        summary += " | " + "；".join(notes)

    return {
        "fatigue_delta": delta,
        "home_b2b": hl["b2b"],
        "away_b2b": al["b2b"],
        "home_rest_days": hl["rest_days"],
        "away_rest_days": al["rest_days"],
        "home_penalty": round(h_pen, 2),
        "away_penalty": round(a_pen, 2),
        "flight_km": dist,
        "notes": notes,
        "summary": summary,
    }


def build_cba_injury_notice() -> Dict[str, Any]:
    """诚实声明 CBA 联盟无官方结构化伤病接口，绝不伪造“全员健康”"""
    empty_side = {
        "penalty": 0.0, "out_count": 0, "q_count": 0,
        "star_out": [], "star_fresh_out": [], "star_long_out": [],
        "star_questionable": [], "players": [],
    }
    return {
        "injury_delta": 0.0,
        "home": dict(empty_side),
        "away": dict(empty_side),
        "has_star_questionable": False,
        "fetch_status": "CBA_NO_OFFICIAL_API",
        "fetched_at": None,
        "source": "CBA联盟无官方伤病接口",
        "summary": "ℹ️ CBA联盟未开放官方伤病单（已启用 Kambi 临场跳盘熔断 + GPT外援风控核查）",
    }


def project_cba_markets(
    final_home_pts: float,
    final_away_pts: float,
    margin_std: float = 12.8,
    total_std: float = 15.5,
    spread_home: Optional[float] = None,
    total_line: Optional[float] = None,
) -> Dict[str, Any]:
    """由主客队最终预期得分解析推算 CBA 胜负独赢、让分(ATS)、大小分(O/U)与 12 档胜分差"""
    mu_m = final_home_pts - final_away_pts
    mu_t = final_home_pts + final_away_pts

    prob_home = float(norm.cdf(mu_m / margin_std))
    prob_home = round(max(0.02, min(0.98, prob_home)), 4)
    prob_away = round(1.0 - prob_home, 4)
    rec_ml = "H" if prob_home >= prob_away else "A"

    spread_pick = spread_prob = spread_edge = None
    if spread_home is not None:
        edge_h = round(mu_m + float(spread_home), 2)
        p_h_cover = float(norm.cdf(edge_h / margin_std))
        if p_h_cover >= 0.5:
            spread_pick = "HOME_COVER"
            spread_prob = round(p_h_cover, 4)
            spread_edge = round(edge_h, 2)
        else:
            spread_pick = "AWAY_COVER"
            spread_prob = round(1.0 - p_h_cover, 4)
            spread_edge = round(-edge_h, 2)

    total_pick = total_prob = total_edge = None
    if total_line is not None:
        edge_over = round(mu_t - float(total_line), 2)
        p_over = float(norm.cdf(edge_over / total_std))
        if p_over >= 0.5:
            total_pick = "OVER"
            total_prob = round(p_over, 4)
            total_edge = round(edge_over, 2)
        else:
            total_pick = "UNDER"
            total_prob = round(1.0 - p_over, 4)
            total_edge = round(-edge_over, 2)

    bands_def = [
        ("H_1_5", "主胜 1-5分", 0.0, 5.5),
        ("H_6_10", "主胜 6-10分", 5.5, 10.5),
        ("H_11_15", "主胜 11-15分", 10.5, 15.5),
        ("H_16_20", "主胜 16-20分", 15.5, 20.5),
        ("H_21_25", "主胜 21-25分", 20.5, 25.5),
        ("H_26P", "主胜 26+分", 25.5, 99.0),
        ("A_1_5", "客胜 1-5分", -5.5, 0.0),
        ("A_6_10", "客胜 6-10分", -10.5, -5.5),
        ("A_11_15", "客胜 11-15分", -15.5, -10.5),
        ("A_16_20", "客胜 16-20分", -20.5, -15.5),
        ("A_21_25", "客胜 21-25分", -25.5, -20.5),
        ("A_26P", "客胜 26+分", -99.0, -25.5),
    ]
    bands = []
    for code, label, lo, hi in bands_def:
        pr = float(norm.cdf((hi - mu_m) / margin_std) - norm.cdf((lo - mu_m) / margin_std))
        bands.append({"code": code, "label": label, "prob": round(max(0.001, pr), 4)})
    bands.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "final_margin": round(mu_m, 2),
        "final_total": round(mu_t, 2),
        "prob_home": prob_home,
        "prob_away": prob_away,
        "recommended_ml": rec_ml,
        "spread_line": spread_home,
        "spread_pick": spread_pick,
        "spread_prob": spread_prob,
        "spread_edge": spread_edge,
        "total_line": total_line,
        "total_pick": total_pick,
        "total_prob": total_prob,
        "total_edge": total_edge,
        "top_margin_bands": bands[:4],
    }


def margin_to_band_code(actual_margin: int) -> str:
    if actual_margin > 0:
        d, p = actual_margin, "H"
    else:
        d, p = abs(actual_margin), "A"
    if d <= 5:
        return f"{p}_1_5"
    if d <= 10:
        return f"{p}_6_10"
    if d <= 15:
        return f"{p}_11_15"
    if d <= 20:
        return f"{p}_16_20"
    if d <= 25:
        return f"{p}_21_25"
    return f"{p}_26P"
