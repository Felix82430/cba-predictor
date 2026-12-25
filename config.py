"""
CBA 中国男子篮球职业联赛量化预测与赛后复盘系统 — 全局配置（cba-v1.5 · 0 成本开源架构）
- 数据源：CBA 官方网站全赛季赛程/历史比分 + Kambi 全球公开 CDN 三盘赔率（独赢/让分/大小分）
- 严守独立隔离原则：独立数据库、独立参数、独立 GitHub Actions 错峰定时，零干扰足球与 NBA 公证期
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
DOCS_DIR = BASE_DIR / "docs"
DB_PATH = DATA_DIR / "cba_predictor.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
MANUAL_INTEL_PATH = DATA_DIR / "manual_intel.json"

# 三站互联导航地址（⚽ 足球 ⇄ 🏀 NBA ⇄ 🐉 CBA）
FOOTBALL_SITE_URL = "https://felix82430.github.io/football-predictor/"
NBA_SITE_URL = "https://felix82430.github.io/nba-predictor/"
CBA_SITE_URL = "https://felix82430.github.io/cba-predictor/"

# CBA 公开实盘公证期（v1.7 强锚定 Kambi 盘口+收紧精选门槛+修复总分下拉，2026-12-26 ~ 2027-01-08 封冻 14 天；前序 v1.6 与内测期历史全账保留）
AUDIT_START_DATE = "2026-12-26"
AUDIT_END_DATE = "2027-01-08"

# 模型版本号
MODEL_VERSION = "cba-v1.7"

# 默认系统设置（参数将由本赛季 CBA 真实赛果无作弊滚动回测校准封板）
DEFAULT_SETTINGS: Dict[str, Any] = {
    "feishu_webhook": "",
    "feishu_secret": "",
    # CBA 40分钟赛制专属核心参数（已由本赛季 84 场无作弊常规赛滚动回测实测残差校准封板）
    "ridge_xi": 0.012,
    "ridge_alpha": 3.0,
    "elo_blend_weight": 0.25,
    "margin_std": 14.3,
    "total_std": 16.3,
    "home_court_pts": 3.0,          # CBA 主场优势明显高于 NBA（长途旅途+主场哨/氛围约 2.8~3.5 分）
    "b2b_away_penalty": 2.2,        # 客场密集赛程/背靠背体能扣分
    "b2b_home_penalty": 1.2,        # 主场密集赛程体能扣分
    "altitude_penalty": 1.4,        # 客队做客乌鲁木齐魔鬼主场/超远跨区额外扣分
    # v1.7 强市场锚定与严控精选风控参数（经 60 场公证期实盘与 76 场全量消融验证：让分MAE 9.33→9.15, 精选 40%→57.1%）
    "margin_debias_scale": 1.22,              # 消除 CBA 岭回归 L2 压缩偏置
    "recent_total_drift_weight": 0.50,        # 近 14 天 CBA 联盟环境总分漂移自适应系数
    "market_anchor_margin_weight": 0.72,      # v1.7 普通盘强锚定 Kambi 让分（市场MAE 8.97 << 裸模型 10.22）
    "deep_spread_anchor_weight": 0.78,        # 中深盘 (10~15分) 提高市场锚定权重
    "ultra_deep_spread_anchor_weight": 0.85,  # 超大深盘 (>=15分) 强锚定防正则假受让
    "market_anchor_total_weight": 0.75,       # v1.7 提高总分市场锚定权重（MAE 13.11→13.03）
    "market_anchor_delta_scale": 0.45,        # v1.7 收紧体能/旅途增量折算防叠加偏离盘口
    "total_pace_adj_scale": 0.0,              # v1.7 关闭重复总分下拉
    "blowout_total_adj_enabled": False,       # v1.7 关闭垃圾时间额外下拉
    "spread_min_edge": 2.5,                   # v1.7 抬高让分精选门槛 (2.0→2.5)
    "total_min_edge": 4.0,                    # v1.7 抬高大小分精选门槛 (2.5→4.0)
    "ml_min_value_odds": 1.35,
    # 自动推送开关
    "auto_push_enabled": True,
}


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def load_settings() -> Dict[str, Any]:
    ensure_dirs()
    merged = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                merged.update(saved)
        except Exception:
            pass
    # 自动友好回退读取兄弟项目的飞书配置（同群推送 0 重复配置）
    if not merged.get("feishu_webhook") and not os.environ.get("FEISHU_WEBHOOK"):
        for sibling_name in ("nba-predictor", "football-predictor"):
            sibling = BASE_DIR.parent / sibling_name / "data" / "settings.json"
            if sibling.exists():
                try:
                    sib = json.loads(sibling.read_text(encoding="utf-8"))
                    if sib.get("feishu_webhook"):
                        merged["feishu_webhook"] = sib["feishu_webhook"]
                    if sib.get("feishu_secret") and not merged.get("feishu_secret"):
                        merged["feishu_secret"] = sib["feishu_secret"]
                    if merged.get("feishu_webhook"):
                        break
                except Exception:
                    pass
    return merged


def save_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs()
    current = load_settings()
    current.update({k: v for k, v in updates.items() if v is not None})
    SETTINGS_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def load_manual_intel(game_id: str) -> list[Dict[str, Any]]:
    ensure_dirs()
    if not MANUAL_INTEL_PATH.exists():
        return []
    try:
        all_data = json.loads(MANUAL_INTEL_PATH.read_text(encoding="utf-8"))
        items = all_data.get(game_id) or []
        return items if isinstance(items, list) else []
    except Exception:
        return []
