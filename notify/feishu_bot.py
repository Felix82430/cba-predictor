"""
CBA 专属飞书机器人推送模块（同群推送，中国红/紫金卡片与足球蓝紫、NBA橙金一眼区分！）
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from config import CBA_SITE_URL, load_settings


def _gen_sign(secret: str, timestamp: str) -> str:
    s = f"{timestamp}\n{secret}"
    h = hmac.new(s.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(h).decode("utf-8")


def send_feishu_card(
    card: Dict[str, Any],
    webhook_url: Optional[str] = None,
    secret: Optional[str] = None,
) -> Dict[str, Any]:
    settings = load_settings()
    url = (webhook_url or os.environ.get("FEISHU_WEBHOOK") or settings.get("feishu_webhook") or "").strip()
    sec = (secret if secret is not None else (os.environ.get("FEISHU_SECRET") or settings.get("feishu_secret") or "")).strip()
    if not url:
        return {"ok": False, "error": "未配置飞书 Webhook"}
    payload: Dict[str, Any] = {"msg_type": "interactive", "card": card}
    if sec:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _gen_sign(sec, ts)
    try:
        with httpx.Client(timeout=10.0) as cli:
            r = cli.post(url, json=payload)
            d = r.json()
            if r.status_code == 200 and isinstance(d, dict) and d.get("code") == 0:
                return {"ok": True, "response": d}
            return {"ok": False, "error": f"飞书返回异常(HTTP {r.status_code})：{d}"}
    except Exception as e:
        return {"ok": False, "error": f"飞书推送异常：{e}"}


def build_cba_daily_card(bundle: List[Dict[str, Any]], title_suffix: str = "每日焦点盘口简报") -> Dict[str, Any]:
    from engine.cba_predictor import _format_non_tie_score, compute_cba_confidence

    enriched = []
    for item in bundle:
        conf = compute_cba_confidence(item["prediction"])
        enriched.append({**item, "conf": conf})
    enriched.sort(key=lambda x: x["conf"].get("rank_score", x["conf"]["score"]), reverse=True)

    light_ic = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}
    top_bits = [
        f"No.{i+1} {e['game']['away_team_cn']}@{e['game']['home_team_cn']}({e['conf']['score']:.0f}分)"
        for i, e in enumerate(enriched[:3])
    ]
    elements: List[Dict[str, Any]] = [
        {
            "tag": "div",
            "text": {
                "tag": "lark_md",
                "content": (
                    "🏆 **🐉 CBA 盘口精选优先（让分/大小分主推 · 剔除<1.35蚊子肉 · 红灯压底）**\n"
                    + " · ".join(top_bits)
                ),
            },
        },
        {"tag": "hr"},
    ]

    for idx, e in enumerate(enriched[:10], 1):
        g = e["game"]
        p = e["prediction"]
        c = e["conf"]
        ic = light_ic.get(p.get("traffic_light", "YELLOW"), "🟡")
        lock_tag = "🔒已锁盘" if p.get("is_locked") else "初判"
        ml_zh = f"{g['home_team_cn']}胜" if p["recommended_ml"] == "H" else f"{g['away_team_cn']}胜"
        ml_prob = p["prob_home"] if p["recommended_ml"] == "H" else p["prob_away"]

        sp_txt = ""
        if p.get("spread_line") is not None and p.get("spread_pick"):
            sp_side = f"{g['home_team_cn']}{p['spread_line']:+.1f}" if p["spread_pick"] == "HOME_COVER" else f"{g['away_team_cn']}{-p['spread_line']:+.1f}"
            sp_badge = "💎精选" if c["is_spread_play"] else ""
            sp_txt = f"让分：**{sp_side}**({p['spread_prob']*100:.0f}%{sp_badge})"

        ou_txt = ""
        if p.get("total_line") is not None and p.get("total_pick"):
            ou_side = f"大分(>{p['total_line']:.1f})" if p["total_pick"] == "OVER" else f"小分(<{p['total_line']:.1f})"
            ou_badge = "🔥精选" if c["is_total_play"] else ""
            ou_txt = f"大小：**{ou_side}**({p['total_prob']*100:.0f}%{ou_badge})"

        ml_warn = "⚠️低赔勿单买" if c.get("is_ml_low_odds") else f"{ml_prob*100:.1f}%"
        ml_txt = f"独赢：**{ml_zh}**({ml_warn})"
        pick_line = " ｜ ".join([x for x in (sp_txt, ou_txt, ml_txt) if x])

        bands = json.loads(p.get("margin_bands_json") or "[]")
        band_str = " / ".join(f"{b['label']}({b['prob']*100:.0f}%)" for b in bands[:2])

        fa_i, fh_i = _format_non_tie_score(float(p["final_away_pts"]), float(p["final_home_pts"]), p["recommended_ml"])
        md = (
            f"**No.{idx} {ic} [{g.get('stage_tag','常规赛')}] {g['away_team_cn']}(客) @ {g['home_team_cn']}(主)**"
            f" · {g['kickoff_bjt'][5:]} · `{c['score']:.0f}分 {lock_tag}`\n"
            f"• 预计比分：**{g['away_team_cn']}(客) {fa_i} : {fh_i} {g['home_team_cn']}(主)**（主净胜 {p['final_margin']:+.1f} / 总分 {p['final_total']:.1f}）\n"
            f"• 盘口主推：{pick_line}\n"
            f"• 胜分差前2：{band_str}\n"
            f"• 体检：{p.get('traffic_note','')}"
        )
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": md}})
        if idx < min(len(enriched), 10):
            elements.append({"tag": "hr"})

    elements.append(
        {"tag": "note", "elements": [{"tag": "plain_text", "content": f"📱 手机直看 CBA 完整盘口与复盘：{CBA_SITE_URL}"}]}
    )
    return {
        "config": {"wide_screen_mode": True},
        "header": {"title": {"tag": "plain_text", "content": f"🐉 CBA 量化 · {title_suffix}"}, "template": "carmine"},
        "elements": elements,
    }


def build_cba_review_card(summary: Dict[str, Any], newly: List[Dict[str, Any]]) -> Dict[str, Any]:
    sp_line = (
        f" ｜ 让分(ATS)：**{summary['spread_hits']}/{summary['spread_total']}（{summary['spread_acc']*100:.1f}%）**"
        if summary.get("spread_acc") is not None else ""
    )
    ou_line = (
        f" ｜ 大小分：**{summary['total_ou_hits']}/{summary['total_ou_count']}（{summary['total_ou_acc']*100:.1f}%）**"
        if summary.get("total_ou_acc") is not None else ""
    )
    sp_p = f"让分 **{summary['spread_profit']:+.1f}元(ROI {summary['spread_roi']:+.1f}%)**" if summary.get("spread_profit") is not None else ""
    ou_p = f"大小 **{summary['total_ou_profit']:+.1f}元(ROI {summary['total_ou_roi']:+.1f}%)**" if summary.get("total_ou_profit") is not None else ""
    ml_p = f"独赢 **{summary['ml_profit']:+.1f}元(ROI {summary['ml_roi']:+.1f}%)**" if summary.get("ml_profit") is not None else ""
    pnl_parts = [x for x in (sp_p, ou_p, ml_p) if x]
    pnl_txt = f"\n**💰 均注100元**：{' ｜ '.join(pnl_parts)}" if pnl_parts else ""

    head_md = (
        f"**累计复盘**：**{summary['total']}** 场（已锁盘 {summary.get('locked_count',0)}/{summary['total']}）\n"
        f"**独赢胜负(2选1)**：**{summary['ml_hits']}/{summary['total']}（{summary['ml_acc']*100:.1f}%）**{sp_line}{ou_line}\n"
        f"**胜分差前2猜中**：**{summary['band_top2_hits']}/{summary['total']}（{summary['band_top2_acc']*100:.1f}%）**"
        f" ｜ 分差均误 {summary.get('avg_margin_err','-')} 分 · 总分均误 {summary.get('avg_total_err','-')} 分"
        f"{pnl_txt}"
    )

    elements: List[Dict[str, Any]] = [{"tag": "div", "text": {"tag": "lark_md", "content": head_md}}, {"tag": "hr"}]
    for idx, r in enumerate(newly[:10], 1):
        ml_tag = "独赢✅" if r["ml_hit"] else "独赢❌"
        sp_tag = "让分✅" if r.get("spread_hit") == 1 else ("让分❌" if r.get("spread_hit") == 0 else "让分➖")
        ou_tag = "大小✅" if r.get("total_hit") == 1 else ("大小❌" if r.get("total_hit") == 0 else "大小➖")
        bd_tag = "🎯胜分差中" if r.get("band_top2_hit") else "胜分差偏"
        md = (
            f"**No.{idx}（{r.get('confidence_score',0):.0f}分）{r['away_team_cn']}(客) {r['actual_away_score']}-{r['actual_home_score']} {r['home_team_cn']}(主)**\n"
            f"• 明牌：**{sp_tag}** ｜ **{ou_tag}** ｜ **{ml_tag}** ｜ {bd_tag}\n"
            f"• {r['root_cause_analysis']}"
        )
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": md}})

    elements.append(
        {"tag": "note", "elements": [{"tag": "plain_text", "content": f"📱 完整 CBA 战绩与历史回测：{CBA_SITE_URL}"}]}
    )
    return {
        "config": {"wide_screen_mode": True},
        "header": {"title": {"tag": "plain_text", "content": "🐉 CBA 每日赛后四维复盘报告"}, "template": "purple"},
        "elements": elements,
    }
