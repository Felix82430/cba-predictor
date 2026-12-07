"""
CBA 双线受控 GPT 只读情报风控官（0 成本云端 GitHub Models + 本机官方 Codex，6h 缓存，绝不覆盖数理概率）
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from config import CACHE_DIR, DATA_DIR, ensure_dirs

GPT_CACHE_PATH = DATA_DIR / "gpt_intel_cache.json"
CACHE_TTL_HOURS = 6.0


def load_gpt_intel_cache() -> Dict[str, Dict[str, Any]]:
    ensure_dirs()
    if not GPT_CACHE_PATH.exists():
        return {}
    try:
        d = json.loads(GPT_CACHE_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_gpt_intel_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    ensure_dirs()
    items = sorted(cache.items(), key=lambda kv: str((kv[1] or {}).get("updated_at") or ""), reverse=True)[:120]
    GPT_CACHE_PATH.write_text(json.dumps(dict(items), ensure_ascii=False, indent=2), encoding="utf-8")


def _is_fresh(entry: Optional[Dict[str, Any]]) -> bool:
    if not entry or not entry.get("updated_at"):
        return False
    try:
        dt = datetime.fromisoformat(str(entry["updated_at"]).replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - dt).total_seconds() < CACHE_TTL_HOURS * 3600
    except Exception:
        return False


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _call_openai_compat(prompt: str, base_url: str, api_key: str, model: str) -> tuple[Optional[str], str]:
    try:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if "models.github.ai" in base_url:
            headers["Accept"] = "application/vnd.github+json"
            headers["X-GitHub-Api-Version"] = "2022-11-28"
        with httpx.Client(timeout=45.0, follow_redirects=True) as cli:
            r = cli.post(
                base_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "你是冷静克制的 CBA 量化风控官，只输出严格合法 JSON，绝不输出任何多余解释文字。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 1600,
                },
            )
            if r.status_code != 200:
                return None, f"HTTP {r.status_code}: {r.text[:160]}"
            if "json" not in (r.headers.get("content-type") or "").lower():
                return None, f"非JSON响应: {r.headers.get('content-type')}"
            data = r.json()
            txt = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            return (txt, "ok") if txt else (None, "空content响应")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _find_codex_bin() -> Optional[str]:
    for cand in ("codex.cmd", "codex.exe", "codex"):
        found = shutil.which(cand)
        if found and not found.lower().endswith(".ps1"):
            return found
    win_apps = Path(r"C:\Program Files\WindowsApps")
    if win_apps.exists():
        try:
            cands = sorted(win_apps.glob("OpenAI.Codex_*/app/resources/codex.exe"), reverse=True)
            if cands:
                return str(cands[0])
        except Exception:
            pass
    return None


def _call_local_codex(prompt: str) -> tuple[Optional[str], str]:
    codex_bin = _find_codex_bin()
    if not codex_bin:
        return None, "未找到本机Codex"
    ensure_dirs()
    fd, tmp_path = tempfile.mkstemp(prefix="codex_cba_", suffix=".txt", dir=str(CACHE_DIR))
    os.close(fd)
    try:
        full_prompt = (
            "不要调用任何工具、不要读取文件、不要执行命令。直接根据下面提供的 CBA 赛事事实，"
            "仅输出一段合法 JSON 对象（不要 markdown 说明）：\n\n" + prompt
        )
        proc = subprocess.run(
            [codex_bin, "exec", "-s", "read-only", "--skip-git-repo-check", "-o", tmp_path, "-"],
            input=full_prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=95,
        )
        if Path(tmp_path).exists():
            txt = Path(tmp_path).read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return txt, "ok"
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip(), "ok"
        return None, f"codex退出码{proc.returncode}"
    except Exception as e:
        return None, f"codex异常({type(e).__name__}): {e}"
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def _invoke_gpt(prompt: str) -> tuple[Optional[str], str, str]:
    errs: List[str] = []
    oa_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if oa_key:
        base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1/chat/completions").strip()
        model = (os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()
        res, err = _call_openai_compat(prompt, base, oa_key, model)
        if res:
            return res, f"OpenAI API ({model})", "ok"
        errs.append(f"OpenAI_API({err})")

    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_TOKEN"):
        res, err = _call_openai_compat(
            prompt,
            "https://models.github.ai/inference/chat/completions",
            os.environ["GITHUB_TOKEN"].strip(),
            "openai/gpt-4o-mini",
        )
        if res:
            return res, "GitHub Models (GPT-4o-mini 免费云端)", "ok"
        errs.append(f"GitHubModels({err})")

    res, err = _call_local_codex(prompt)
    if res:
        return res, "OpenAI Codex (本机 GPT 会员)", "ok"
    errs.append(f"LocalCodex({err})")

    return None, "", " | ".join(errs)


def refresh_cba_gpt_intel(games_out: List[Dict[str, Any]], max_games: int = 8, force: bool = False) -> Dict[str, Any]:
    cache = load_gpt_intel_cache()
    now_utc = datetime.now(timezone.utc)
    need: List[Dict[str, Any]] = []

    for g in games_out:
        if g.get("status") != "SCHEDULED" or not g.get("prediction"):
            continue
        try:
            kdt = datetime.fromisoformat(str(g["kickoff_utc"]).replace("Z", "+00:00"))
            hrs = (kdt - now_utc).total_seconds() / 3600.0
            if not (0.0 <= hrs <= 42.0):
                continue
        except Exception:
            continue
        gid = g["game_id"]
        if (not force) and _is_fresh(cache.get(gid)):
            continue
        need.append(g)

    if not need:
        return cache

    target_list = need[:max_games]
    chunk_size = 4
    total_saved = 0
    for start in range(0, len(target_list), chunk_size):
        batch = target_list[start : start + chunk_size]
        briefs = []
        for g in batch:
            p = g["prediction"]
            c = p.get("confidence") or {}
            fat = p.get("fatigue") or {}
            briefs.append(
                {
                    "game_id": g["game_id"],
                    "matchup": f"{g['away_team_cn']}(客 {g.get('away_record','')}) @ {g['home_team_cn']}(主 {g.get('home_record','')})",
                    "kickoff_bjt": g["kickoff_bjt"],
                    "model_proj": f"预计 {g['away_team_cn']} {p['final_away_pts']}:{p['final_home_pts']} {g['home_team_cn']}（主净胜{p['final_margin']:+.1f} / 总分{p['final_total']:.1f}）",
                    "confidence": f"{c.get('score',0)}分 {p.get('traffic_light')} 主推={c.get('primary_market')}",
                    "spread": f"{p.get('spread_line')} / {p.get('spread_pick')} (差+{p.get('spread_edge')})" if p.get("spread_line") is not None else "待开盘",
                    "total": f"{p.get('total_line')} / {p.get('total_pick')} (差+{p.get('total_edge')})" if p.get("total_line") is not None else "待开盘",
                    "fatigue": fat.get("summary", ""),
                    "odds_trend": p.get("odds_trend_note", ""),
                    "traffic_note": p.get("traffic_note", ""),
                }
            )

        prompt = (
            "请你以【冷静挑刺的 CBA 资深风控合伙人】身份，审阅以下即将开打的 CBA 量化预测摘要（注意 CBA 无官方伤病单，临场外援轮换与主客场旅途影响极大）。"
            "你只做【只读风控提醒】，不要瞎改胜率或瞎猜精确比分。\n"
            "严格输出一个 JSON 对象，Key 必须是每场的 game_id，Value 格式固定为：\n"
            '{"headline":"不超过24字的一针见血风控定性","risk_level":"LOW或MEDIUM或HIGH",'
            '"watch_points":["看点1(结合让分/盘口/主客场旅途/4节7人次外援)","看点2"],"cold_water":"一句话泼冷水：指出最可能翻车的隐患"}\n\n'
            "待审场次：\n" + json.dumps(briefs, ensure_ascii=False)
        )

        raw, provider, err_msg = _invoke_gpt(prompt)
        if not raw:
            print(f"[CBA GPT风控官] 批次({len(batch)}场)未返回: {err_msg}")
            continue
        parsed = _extract_json_obj(raw)
        if not parsed:
            print(f"[CBA GPT风控官] 批次JSON解析失败({provider})")
            continue

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        saved_batch = 0
        for g in batch:
            gid = g["game_id"]
            item = parsed.get(gid)
            if not isinstance(item, dict):
                continue
            rl = str(item.get("risk_level") or "MEDIUM").upper()
            if rl not in ("LOW", "MEDIUM", "HIGH"):
                rl = "MEDIUM"
            wps = item.get("watch_points") or []
            if isinstance(wps, str):
                wps = [wps]
            cache[gid] = {
                "headline": str(item.get("headline") or "").strip()[:60],
                "risk_level": rl,
                "watch_points": [str(x).strip()[:90] for x in wps if str(x).strip()][:3],
                "cold_water": str(item.get("cold_water") or "").strip()[:120],
                "provider": provider,
                "updated_at": ts,
            }
            saved_batch += 1
        total_saved += saved_batch
        print(f"[CBA GPT风控官] 批次成功({provider}): {saved_batch}/{len(batch)} 场")

    if total_saved > 0:
        save_gpt_intel_cache(cache)
    return cache
