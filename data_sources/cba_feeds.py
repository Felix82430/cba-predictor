"""
CBA 0 成本双数据源对接引擎：
1. CBA 官方网站（portal-server.cbaleague.com/home/home_schedules）：
   全赛季 490 场官方赛程、实时状态、完场历史比分、实时战绩（免登录 JSON）
2. Kambi 全球公开 CDN（eu-offering-api.kambicdn.com/.../basketball/china/cba.json）：
   免密钥、0 反爬、全球 CDN 秒通的 CBA 三盘实时赔率（独赢 / 让分 / 大小分 + 双边真实水位）
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pandas as pd

from config import CACHE_DIR, ensure_dirs
from data_sources.cba_teams import (
    get_team_info,
    is_valid_cba_abbr,
    resolve_cba_abbr,
)

CBA_SCHEDULES_URL = "https://portal-server.cbaleague.com/home/home_schedules"
KAMBI_CBA_URLS = [
    "https://eu-offering-api.kambicdn.com/offering/v2018/ub/listView/basketball/china/cba.json?lang=en_GB&market=GB&useCombined=true",
    "https://eu-offering-api.kambicdn.com/offering/v2018/paf/listView/basketball/china/cba.json?lang=en_GB&market=SE&useCombined=true",
]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}
BJT = timezone(timedelta(hours=8))


def power_devig_2way(odds_a: float, odds_b: float) -> Tuple[float, float]:
    """2-way 幂次去水（Power Devigging）还原无水真实概率"""
    if not odds_a or not odds_b or odds_a <= 1.01 or odds_b <= 1.01:
        return 0.5, 0.5
    qa, qb = 1.0 / odds_a, 1.0 / odds_b
    lo, hi = 0.2, 4.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        s = (qa ** mid) + (qb ** mid)
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    pa = qa ** k
    pb = qb ** k
    tot = pa + pb
    return round(pa / tot, 4), round(pb / tot, 4)


def _fetch_raw_cba_schedules(force_refresh: bool = False) -> List[Dict[str, Any]]:
    ensure_dirs()
    cache_file = CACHE_DIR / "cba_home_schedules.json"
    if not force_refresh and cache_file.exists():
        if (time.time() - cache_file.stat().st_mtime) < 180:
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    return data
            except Exception:
                pass
    try:
        with httpx.Client(timeout=15.0, headers=HEADERS, follow_redirects=True) as cli:
            r = cli.get(CBA_SCHEDULES_URL)
            if r.status_code == 200:
                j = r.json()
                rows = j.get("data") or []
                if isinstance(rows, list) and rows:
                    cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                    return rows
    except Exception:
        pass
    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def fetch_kambi_cba_odds() -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """
    拉取 Kambi 公开 CDN 的 CBA 三盘实时赔率。
    返回映射: {(bjt_date, home_abbr, away_abbr): odds_dict} 以及备份键 {(home_abbr, away_abbr): odds_dict}
    """
    evs: List[Dict[str, Any]] = []
    with httpx.Client(timeout=12.0, headers=HEADERS, follow_redirects=True) as cli:
        for url in KAMBI_CBA_URLS:
            try:
                r = cli.get(url)
                if r.status_code == 200:
                    j = r.json()
                    cand = j.get("events") or []
                    if cand:
                        evs = cand
                        break
            except Exception:
                continue

    out: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for item in evs:
        try:
            ev = item.get("event") or {}
            home_nm = str(ev.get("homeName") or "").strip()
            away_nm = str(ev.get("awayName") or "").strip()
            h_ab = resolve_cba_abbr(name=home_nm)
            a_ab = resolve_cba_abbr(name=away_nm)
            if not (is_valid_cba_abbr(h_ab) and is_valid_cba_abbr(a_ab)) or h_ab == a_ab:
                continue
            start_iso = str(ev.get("start") or "")
            try:
                dt_utc = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
                bjt_date = dt_utc.astimezone(BJT).strftime("%Y-%m-%d")
            except Exception:
                bjt_date = ""

            od: Dict[str, Any] = {
                "source": "Kambi(Unibet)",
                "home_ml": None,
                "away_ml": None,
                "spread_home": None,
                "spread_home_odds": None,
                "spread_away_odds": None,
                "over_under_line": None,
                "over_odds": None,
                "under_odds": None,
            }

            for bo in item.get("betOffers") or []:
                crit = str((bo.get("criterion") or {}).get("label") or "").lower()
                ocs = bo.get("outcomes") or []
                if len(ocs) != 2:
                    continue

                def _dec(raw_o: Any) -> Optional[float]:
                    if raw_o is None:
                        return None
                    try:
                        v = float(raw_o) / 1000.0
                        return round(v, 3) if v > 1.01 else None
                    except Exception:
                        return None

                def _line(raw_l: Any) -> Optional[float]:
                    if raw_l is None:
                        return None
                    try:
                        return round(float(raw_l) / 1000.0, 2)
                    except Exception:
                        return None

                if "moneyline" in crit or "match odds" in crit or "winner" in crit:
                    for oc in ocs:
                        lbl = str(oc.get("label") or oc.get("participant") or "")
                        ab = resolve_cba_abbr(name=lbl)
                        val = _dec(oc.get("odds"))
                        if ab == h_ab:
                            od["home_ml"] = val
                        elif ab == a_ab:
                            od["away_ml"] = val
                elif "spread" in crit or "handicap" in crit:
                    # 取主线（最接近 1.90 水位的让分线）
                    if od["spread_home"] is None:
                        for oc in ocs:
                            lbl = str(oc.get("label") or oc.get("participant") or "")
                            ab = resolve_cba_abbr(name=lbl)
                            val = _dec(oc.get("odds"))
                            ln = _line(oc.get("line"))
                            if ab == h_ab:
                                od["spread_home"] = ln
                                od["spread_home_odds"] = val
                            elif ab == a_ab:
                                od["spread_away_odds"] = val
                elif "total points" in crit or "total" in crit:
                    if od["over_under_line"] is None:
                        for oc in ocs:
                            lbl = str(oc.get("label") or "").lower()
                            val = _dec(oc.get("odds"))
                            ln = _line(oc.get("line"))
                            if "over" in lbl:
                                od["over_under_line"] = ln
                                od["over_odds"] = val
                            elif "under" in lbl:
                                od["under_odds"] = val

            if bjt_date:
                out[(bjt_date, h_ab, a_ab)] = od
            out[("", h_ab, a_ab)] = od
        except Exception:
            continue
    return out


def _map_cba_status(raw_status: Any, h_score: Any, a_score: Any, kickoff_utc: datetime) -> str:
    """CBA 官网 Status: 1=未开赛, 2/3=进行中, 4=已完场"""
    try:
        st = int(raw_status)
    except Exception:
        st = 1
    if st == 4 and h_score is not None and a_score is not None:
        return "FINISHED"
    if st in (2, 3):
        return "LIVE"
    now_utc = datetime.now(timezone.utc)
    if st == 1 and now_utc > kickoff_utc + timedelta(hours=4) and h_score is not None and a_score is not None:
        return "FINISHED"
    return "SCHEDULED"


def fetch_cba_scoreboard(days_back: int = 4, days_ahead: int = 6, force_refresh: bool = True) -> List[Dict[str, Any]]:
    """同步近 days_back ~ 未来 days_ahead 天 CBA 官方赛程 + 叠加 Kambi 三盘赔率"""
    raw_rows = _fetch_raw_cba_schedules(force_refresh=force_refresh)
    odds_map = fetch_kambi_cba_odds()
    now_bjt = datetime.now(BJT)
    min_date = (now_bjt - timedelta(days=days_back)).strftime("%Y-%m-%d")
    max_date = (now_bjt + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    games: List[Dict[str, Any]] = []
    for row in raw_rows:
        try:
            d_str = str(row.get("dates") or "").strip()[:10]
            t_str = str(row.get("time") or "19:35").strip()[:5]
            if not d_str or not (min_date <= d_str <= max_date):
                continue

            h_ab = resolve_cba_abbr(team_id=row.get("HomeTeamID"), name=row.get("HomeTeamName"))
            a_ab = resolve_cba_abbr(team_id=row.get("VisitingTeamID"), name=row.get("VisitingTeamName"))
            if not (is_valid_cba_abbr(h_ab) and is_valid_cba_abbr(a_ab)) or h_ab == a_ab:
                continue

            h_info = get_team_info(h_ab)
            a_info = get_team_info(a_ab)
            dt_bjt = datetime.strptime(f"{d_str} {t_str}", "%Y-%m-%d %H:%M").replace(tzinfo=BJT)
            dt_utc = dt_bjt.astimezone(timezone.utc)
            kickoff_utc = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            kickoff_bjt = dt_bjt.strftime("%Y-%m-%d %H:%M")

            hs = int(row["HomeTeamScore"]) if row.get("HomeTeamScore") not in (None, "", "-") else None
            as_ = int(row["VisitingTeamScore"]) if row.get("VisitingTeamScore") not in (None, "", "-") else None
            status = _map_cba_status(row.get("Status"), hs, as_, dt_utc)

            stype = int(row.get("ScheduleTypeID") or 1)
            rnd = row.get("Round")
            stage_tag = f"常规赛 第{rnd}轮" if (stype == 1 and rnd) else ("俱乐部杯/季前" if stype == 3 else "常规赛")

            h_rec = f"{row.get('HomeTeamWins')}-{row.get('HomeTeamLosses')}" if row.get("HomeTeamWins") is not None else ""
            a_rec = f"{row.get('VisitingTeamWins')}-{row.get('VisitingTeamLosses')}" if row.get("VisitingTeamWins") is not None else ""

            # 仅对未开赛或临近赛程挂 Kambi 三盘赔率（避免历史完场错挂次日赔率）
            od = {}
            if status in ("SCHEDULED", "LIVE"):
                od = odds_map.get((d_str, h_ab, a_ab)) or odds_map.get(("", h_ab, a_ab)) or {}

            sid = str(row.get("ScheduleID") or f"{d_str}_{a_ab}_{h_ab}")
            games.append(
                {
                    "game_id": f"CBA_{sid}",
                    "cba_schedule_id": sid,
                    "stage_tag": stage_tag,
                    "schedule_type": stype,
                    "home_abbr": h_ab,
                    "away_abbr": a_ab,
                    "home_team_en": h_info["en"],
                    "away_team_en": a_info["en"],
                    "home_team_cn": h_info["cn"],
                    "away_team_cn": a_info["cn"],
                    "home_conf": h_info["conf"],
                    "away_conf": a_info["conf"],
                    "home_record": h_rec,
                    "away_record": a_rec,
                    "kickoff_utc": kickoff_utc,
                    "kickoff_bjt": kickoff_bjt,
                    "status": status,
                    "home_score": hs if status in ("LIVE", "FINISHED") else None,
                    "away_score": as_ if status in ("LIVE", "FINISHED") else None,
                    "linescores_json": "{}",
                    "venue": f"{h_info['city']}主场" if h_info.get("city") else "",
                    "odds": od,
                }
            )
        except Exception:
            continue
    games.sort(key=lambda x: x["kickoff_utc"])
    return games


def fetch_cba_season_history(force_refresh: bool = False, regular_only: bool = False) -> pd.DataFrame:
    """提取 CBA 官网本赛季全部已完场真实赛果（用于岭回归、ELO、体能与无作弊历史滚动回测）"""
    raw_rows = _fetch_raw_cba_schedules(force_refresh=force_refresh)
    out: List[Dict[str, Any]] = []
    for row in raw_rows:
        try:
            if int(row.get("Status") or 0) != 4:
                continue
            stype = int(row.get("ScheduleTypeID") or 1)
            if regular_only and stype != 1:
                continue
            hs_raw = row.get("HomeTeamScore")
            as_raw = row.get("VisitingTeamScore")
            if hs_raw in (None, "", "-") or as_raw in (None, "", "-"):
                continue
            hs, as_ = int(hs_raw), int(as_raw)
            if hs <= 0 or as_ <= 0 or hs == as_:
                continue
            h_ab = resolve_cba_abbr(team_id=row.get("HomeTeamID"), name=row.get("HomeTeamName"))
            a_ab = resolve_cba_abbr(team_id=row.get("VisitingTeamID"), name=row.get("VisitingTeamName"))
            if not (is_valid_cba_abbr(h_ab) and is_valid_cba_abbr(a_ab)) or h_ab == a_ab:
                continue
            d_str = str(row.get("dates") or "").strip()[:10]
            t_str = str(row.get("time") or "19:35").strip()[:5]
            dt_bjt = datetime.strptime(f"{d_str} {t_str}", "%Y-%m-%d %H:%M").replace(tzinfo=BJT)
            kickoff_utc = dt_bjt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            out.append(
                {
                    "GameId": f"CBA_{row.get('ScheduleID')}",
                    "Date": d_str,
                    "KickoffUTC": kickoff_utc,
                    "ScheduleType": stype,
                    "HomeAbbr": h_ab,
                    "AwayAbbr": a_ab,
                    "HomeScore": hs,
                    "AwayScore": as_,
                }
            )
        except Exception:
            continue
    if not out:
        return pd.DataFrame(columns=["GameId", "Date", "KickoffUTC", "ScheduleType", "HomeAbbr", "AwayAbbr", "HomeScore", "AwayScore"])
    df = pd.DataFrame(out)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("KickoffUTC").drop_duplicates(subset=["GameId"], keep="last").reset_index(drop=True)
