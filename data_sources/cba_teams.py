"""
CBA 20 支职业球队完整映射表（官网 TeamID / 中文简称 / 冠名全称 / Kambi 英文队名 / 主场经纬度 / 魔鬼客场标记）
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

# 20 支 CBA 球队权威表（严格核对 2026-2027 赛季 CBA 官网 TeamID）
CBA_TEAMS: Dict[str, Dict[str, Any]] = {
    "BJS": {
        "cba_id": 29115, "cn": "北京首钢", "full_cn": "北京首钢", "en": "Beijing Shougang Ducks",
        "conf": "NORTH", "city": "北京", "lat": 39.9042, "lon": 116.4074, "tough_road": False,
        "aliases": ["北京首钢", "北京北汽", "北京鸭", "北京", "beijing shougang ducks", "beijing ducks", "beijing shougang"],
    },
    "BJK": {
        "cba_id": 29136, "cn": "北京北控", "full_cn": "北京控股", "en": "Beijing Royal Fighters",
        "conf": "NORTH", "city": "北京", "lat": 39.9929, "lon": 116.3965, "tough_road": False,
        "aliases": ["北京控股", "北京北控", "北控", "beijing royal fighters", "beijing konggu", "royal fighters"],
    },
    "XJI": {
        "cba_id": 29117, "cn": "新疆", "full_cn": "新疆广汇能源", "en": "Xinjiang Flying Tigers",
        "conf": "NORTH", "city": "乌鲁木齐", "lat": 43.8256, "lon": 87.6168, "tough_road": True,
        "aliases": ["新疆广汇能源", "新疆广汇", "新疆伊力特", "新疆", "xinjiang flying tigers", "xinjiang"],
    },
    "JSU": {
        "cba_id": 29118, "cn": "江苏", "full_cn": "江苏肯帝亚", "en": "Jiangsu Dragons",
        "conf": "SOUTH", "city": "南京", "lat": 32.0603, "lon": 118.7969, "tough_road": False,
        "aliases": ["江苏肯帝亚", "江苏龙", "江苏", "jiangsu dragons", "jiangsu kendia", "jiangsu"],
    },
    "GDO": {
        "cba_id": 29124, "cn": "广东", "full_cn": "广东东阳光", "en": "Guangdong Southern Tigers",
        "conf": "SOUTH", "city": "东莞", "lat": 23.0207, "lon": 113.7518, "tough_road": False,
        "aliases": ["广东东阳光", "广东华南虎", "广东宏远", "广东", "guangdong southern tigers", "guangdong"],
    },
    "SHH": {
        "cba_id": 29125, "cn": "上海", "full_cn": "上海久事", "en": "Shanghai Sharks",
        "conf": "SOUTH", "city": "上海", "lat": 31.2304, "lon": 121.4737, "tough_road": False,
        "aliases": ["上海久事", "上海大鲨鱼", "上海", "shanghai sharks", "shanghai"],
    },
    "SIC": {
        "cba_id": 29127, "cn": "四川", "full_cn": "四川锦城", "en": "Sichuan Blue Whales",
        "conf": "SOUTH", "city": "成都", "lat": 30.5728, "lon": 104.0668, "tough_road": False,
        "aliases": ["四川锦城", "四川金强", "四川丰谷酒业", "四川", "sichuan blue whales", "sichuan"],
    },
    "ZJG": {
        "cba_id": 29128, "cn": "广厦", "full_cn": "浙江浙商证券", "en": "Zhejiang Guangsha Lions",
        "conf": "SOUTH", "city": "杭州", "lat": 30.2741, "lon": 120.1551, "tough_road": False,
        "aliases": ["浙江浙商证券", "浙江方兴渡", "浙江广厦", "广厦", "zhejiang guangsha lions", "zhejiang lions", "guangsha"],
    },
    "ZJC": {
        "cba_id": 29140, "cn": "浙江稠州", "full_cn": "浙江稠州金租", "en": "Zhejiang Golden Bulls",
        "conf": "SOUTH", "city": "绍兴", "lat": 30.0024, "lon": 120.5802, "tough_road": False,
        "aliases": ["浙江稠州金租", "浙江稠州", "浙江金牛", "zhejiang golden bulls", "zhejiang chouzhou"],
    },
    "LIA": {
        "cba_id": 29129, "cn": "辽宁", "full_cn": "辽宁本钢", "en": "Liaoning Flying Leopards",
        "conf": "NORTH", "city": "沈阳", "lat": 41.8057, "lon": 123.4315, "tough_road": False,
        "aliases": ["辽宁本钢", "辽宁飞豹", "辽宁", "liaoning flying leopards", "liaoning"],
    },
    "SHD": {
        "cba_id": 29130, "cn": "山东", "full_cn": "山东高速", "en": "Shandong Heroes",
        "conf": "NORTH", "city": "济南", "lat": 36.6512, "lon": 117.1201, "tough_road": False,
        "aliases": ["山东高速", "山东麒麟", "山东", "shandong heroes", "shandong hi-speed", "shandong"],
    },
    "SHZ": {
        "cba_id": 29131, "cn": "深圳", "full_cn": "深圳马可波罗", "en": "Shenzhen Aviators",
        "conf": "SOUTH", "city": "深圳", "lat": 22.5431, "lon": 114.0579, "tough_road": False,
        "aliases": ["深圳马可波罗", "深圳烈豹", "深圳", "shenzhen aviators", "shenzhen leopards", "shenzhen"],
    },
    "SHX": {
        "cba_id": 29132, "cn": "山西", "full_cn": "山西汾酒", "en": "Shanxi Loongs",
        "conf": "NORTH", "city": "太原", "lat": 37.8706, "lon": 112.5489, "tough_road": False,
        "aliases": ["山西汾酒", "山西国投", "山西猛龙", "山西", "shanxi loongs", "shanxi brave dragons", "shanxi"],
    },
    "NJG": {
        "cba_id": 29133, "cn": "同曦", "full_cn": "南京同曦宙光", "en": "Nanjing Monkey Kings",
        "conf": "SOUTH", "city": "南京", "lat": 31.9526, "lon": 118.8400, "tough_road": False,
        "aliases": ["南京同曦宙光", "南京头排苏酒", "南京同曦", "同曦", "nanjing monkey kings", "nanjing tongxi", "nanjing"],
    },
    "FUJ": {
        "cba_id": 29134, "cn": "福建", "full_cn": "福建晋江文旅", "en": "Fujian Sturgeons",
        "conf": "SOUTH", "city": "晋江", "lat": 24.8073, "lon": 118.5763, "tough_road": False,
        "aliases": ["福建晋江文旅", "福建浔兴", "福建", "fujian sbs sturgeons", "fujian sturgeons", "fujian"],
    },
    "QDO": {
        "cba_id": 29135, "cn": "青岛", "full_cn": "青岛崂山啤酒", "en": "Qingdao Eagles",
        "conf": "NORTH", "city": "青岛", "lat": 36.0671, "lon": 120.3826, "tough_road": False,
        "aliases": ["青岛崂山啤酒", "青岛国信制药", "青岛雄鹰", "青岛", "qingdao eagles", "qingdao double star", "qingdao"],
    },
    "JIL": {
        "cba_id": 29137, "cn": "吉林", "full_cn": "长白山恩都里", "en": "Jilin Northeast Tigers",
        "conf": "NORTH", "city": "长春", "lat": 43.8171, "lon": 125.3235, "tough_road": False,
        "aliases": ["长白山恩都里", "九台农商银行", "吉林东北虎", "吉林", "jilin northeast tigers", "jilin"],
    },
    "TJX": {
        "cba_id": 29138, "cn": "天津", "full_cn": "天津先行者", "en": "Tianjin Pioneers",
        "conf": "NORTH", "city": "天津", "lat": 39.0842, "lon": 117.2009, "tough_road": False,
        "aliases": ["天津先行者", "天津荣钢", "天津", "tianjin pioneers", "tianjin"],
    },
    "GZH": {
        "cba_id": 29139, "cn": "广州", "full_cn": "广州智都集团", "en": "Guangzhou Long Lions",
        "conf": "SOUTH", "city": "广州", "lat": 23.1291, "lon": 113.2644, "tough_road": False,
        "aliases": ["广州智都集团", "广州朗肽海本", "广州龙狮", "广州", "guangzhou long lions", "guangzhou loong lions", "guangzhou"],
    },
    "NBO": {
        "cba_id": 100074683, "cn": "宁波", "full_cn": "宁波町渥", "en": "Ningbo Rockets",
        "conf": "SOUTH", "city": "宁波", "lat": 29.8683, "lon": 121.5440, "tough_road": False,
        "aliases": ["宁波町渥", "宁波富邦", "宁波火箭", "宁波", "ningbo rockets", "ningbo"],
    },
}

_ID_TO_ABBR: Dict[int, str] = {int(v["cba_id"]): k for k, v in CBA_TEAMS.items()}
_ALIAS_TO_ABBR: Dict[str, str] = {}
for _ab, _info in CBA_TEAMS.items():
    _ALIAS_TO_ABBR[_ab.lower()] = _ab
    for _al in _info["aliases"]:
        _ALIAS_TO_ABBR[_al.lower().strip()] = _ab


def is_valid_cba_abbr(abbr: str) -> bool:
    return str(abbr or "").upper().strip() in CBA_TEAMS


def resolve_cba_abbr(team_id: Optional[int] = None, name: Optional[str] = None) -> str:
    if team_id is not None:
        try:
            hit = _ID_TO_ABBR.get(int(team_id))
            if hit:
                return hit
        except Exception:
            pass
    raw = str(name or "").strip()
    if not raw:
        return "UNK"
    low = re.sub(r"\s+", " ", raw.lower())
    if low in _ALIAS_TO_ABBR:
        return _ALIAS_TO_ABBR[low]
    # 按最长别名子串匹配，避免“浙江”误伤“浙江广厦”与“浙江稠州”或“北京”误伤“北京控股”
    for al in sorted(_ALIAS_TO_ABBR.keys(), key=len, reverse=True):
        if len(al) >= 2 and al in low:
            return _ALIAS_TO_ABBR[al]
    return "UNK"


def get_team_info(abbr: str) -> Dict[str, Any]:
    ab = str(abbr or "").upper().strip()
    if ab in CBA_TEAMS:
        return CBA_TEAMS[ab]
    return {
        "cba_id": 0, "cn": ab or "未知", "full_cn": ab or "未知", "en": ab or "UNK",
        "conf": "NORTH", "city": "", "lat": 35.0, "lon": 115.0, "tough_road": False,
    }


def to_cn_team(abbr: str) -> str:
    return get_team_info(abbr)["cn"]


def flight_distance_km(abbr_a: str, abbr_b: str) -> float:
    ta, tb = get_team_info(abbr_a), get_team_info(abbr_b)
    lat1, lon1 = math.radians(ta["lat"]), math.radians(ta["lon"])
    lat2, lon2 = math.radians(tb["lat"]), math.radians(tb["lon"])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return round(2 * 6371.0 * math.asin(min(1.0, math.sqrt(h))), 1)


def is_tough_road_home(abbr: str) -> Optional[str]:
    ab = str(abbr or "").upper().strip()
    if ab == "XJI":
        return "乌鲁木齐魔鬼客场(高海拔+跨时区)"
    return None
