"""Real-time 13-league football injury & suspension tracker (24/7 cloud-ready).

Sources (100% free, public, unauthenticated HTTP 200):
  1. Official Premier League FPL API (fantasy.premierleague.com/api/bootstrap-static/)
     -> Real-time official PL status (injured/suspended/doubtful), chance_of_playing_next_round, news & return dates.
  2. SportsGambler public football injury tables across all 13 app leagues
     (ENG, ESP, ITA, GER, FRA, UCL, UEL, UECL, ENG2, POR, NED, SCO, TUR).

Outputs a compact JSON cache at sample_data/pro_analytics/live_injuries_cache.json
synced automatically every ~4h by GitHub Actions (sync_live_cloud_data.py) and
refreshable lazily in background if stale (>6h).
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import ssl
import threading
import unicodedata as _ud
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PRO_DIR = BASE_DIR / "sample_data" / "pro_analytics"
INJURIES_CACHE_PATH = PRO_DIR / "live_injuries_cache.json"

VN_TZ = timezone(timedelta(hours=7))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NCKH-TUD65-InjurySync/1.0",
    "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
}

SPORTSGAMBLER_LEAGUES: list[tuple[str, str]] = [
    ("ENG", "england-premier-league"),
    ("ESP", "spain-la-liga"),
    ("ITA", "italy-serie-a"),
    ("GER", "germany-bundesliga"),
    ("FRA", "france-ligue-1"),
    ("UCL", "uefa-champions-league"),
    ("UEL", "uefa-europa-league"),
    ("UECL", "uefa-europa-conference-league"),
    ("ENG2", "england-championship"),
    ("POR", "portugal-primeira-liga"),
    ("NED", "netherlands-eredivisie"),
    ("SCO", "scottish-premiership"),
    ("TUR", "turkey-super-lig"),
]

_TEAM_ALIASES: dict[str, str] = {
    "paris saint germain": "psg",
    "paris sg": "psg",
    "inter milan": "inter",
    "internazionale": "inter",
    "inter": "inter",
    "ac milan": "milan",
    "milan": "milan",
    "bayern munich": "bayern",
    "bayern munchen": "bayern",
    "fc bayern": "bayern",
    "atletico madrid": "atletico",
    "atletico de madrid": "atletico",
    "athletic bilbao": "athletic club",
    "athletic club": "athletic club",
    "manchester city": "man city",
    "man city": "man city",
    "manchester united": "man utd",
    "man utd": "man utd",
    "man united": "man utd",
    "tottenham hotspur": "tottenham",
    "spurs": "tottenham",
    "newcastle united": "newcastle",
    "west ham united": "west ham",
    "wolverhampton wanderers": "wolves",
    "wolves": "wolves",
    "brighton hove albion": "brighton",
    "brighton and hove albion": "brighton",
    "nottingham forest": "nottm forest",
    "nottm forest": "nottm forest",
    "nott m forest": "nottm forest",
    "afc bournemouth": "bournemouth",
    "borussia dortmund": "dortmund",
    "bayer leverkusen": "leverkusen",
    "bayer 04 leverkusen": "leverkusen",
    "rb leipzig": "leipzig",
    "borussia m gladbach": "gladbach",
    "borussia monchengladbach": "gladbach",
    "m gladbach": "gladbach",
    "eintracht frankfurt": "frankfurt",
    "vfb stuttgart": "stuttgart",
    "olympique lyonnais": "lyon",
    "olympique marseille": "marseille",
    "olympique de marseille": "marseille",
    "sporting cp": "sporting",
    "sporting lisbon": "sporting",
    "psv eindhoven": "psv",
    "bodo glimt": "bodo glimt",
    "stade rennais": "rennes",
    "mainz": "mainz 05",
    "mainz 05": "mainz 05",
    "1 fsv mainz 05": "mainz 05",
    "fc koln": "koln",
    "1 fc koln": "koln",
    "cologne": "koln",
    "le havre ac": "le havre",
    "real betis balompie": "real betis",
    "celta vigo": "celta",
    "celta de vigo": "celta",
    "deportivo alaves": "alaves",
    "rayo vallecano": "rayo vallecano",
    "real sociedad": "real sociedad",
    "hellas verona": "verona",
    "como 1907": "como",
    "leeds united": "leeds",
    "leicester city": "leicester",
    "ipswich town": "ipswich",
    "coventry city": "coventry",
    "hull city": "hull",
    "sheffield united": "sheffield utd",
    "sheffield wednesday": "sheffield wed",
    "west bromwich albion": "west brom",
    "blackburn rovers": "blackburn",
    "queens park rangers": "qpr",
}

_CHAR_MAP = str.maketrans(
    {
        "ø": "o",
        "Ø": "o",
        "ł": "l",
        "Ł": "l",
        "đ": "d",
        "Đ": "d",
        "ð": "d",
        "Ð": "d",
        "ß": "ss",
        "æ": "ae",
        "Æ": "ae",
        "œ": "oe",
        "Œ": "oe",
    }
)

_STATUS_VI = {
    "injured": "Chấn thương",
    "suspended": "Treo giò",
    "doubtful": "Bỏ ngỏ",
}

_STATUS_ORDER = {"injured": 0, "suspended": 1, "doubtful": 2}

_BG_REFRESH_LOCK = threading.Lock()
_BG_REFRESH_RUNNING = False


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _norm_text(s: str) -> str:
    raw = str(s or "").translate(_CHAR_MAP)
    dec = "".join(c for c in _ud.normalize("NFKD", raw) if not _ud.combining(c))
    cleaned = "".join(ch if ch.isalnum() else " " for ch in dec.lower())
    return " ".join(cleaned.split())


def team_injury_key(team_name: str) -> str:
    k = _norm_text(team_name)
    for prefix in ("fc ", "cf ", "ac ", "as ", "sc ", "ssc ", "rc ", "rcd ", "cd ", "ud ", "ca ", "afc ", "sv ", "vfb ", "vfl ", "tsg ", "ogc ", "aj ", "sk ", "fk ", "nk "):
        if k.startswith(prefix):
            k = k[len(prefix):]
    for suffix in (" fc", " cf", " sc", " ac", " afc", " cfc", " bc", " fk"):
        if k.endswith(suffix):
            k = k[:-len(suffix)]
    k = k.strip()
    return _TEAM_ALIASES.get(k, k)


def _strip_tags(raw_html: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw_html or ""))
    txt = html.unescape(txt)
    return " ".join(txt.split()).strip()


def _safe_int(val, default: int = 0) -> int:
    try:
        s = str(val or "").strip()
        if not s or s == "-":
            return default
        return int(float(s))
    except (TypeError, ValueError):
        return default


def _parse_sportsgambler_page(league_code: str, slug: str, ctx: ssl.SSLContext) -> list[dict]:
    """Parse one public SportsGambler league injury page into clean team/player records."""
    url = f"https://www.sportsgambler.com/injuries/football/{slug}/"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=12, context=ctx) as resp:
            if resp.status != 200:
                return []
            body = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return []

    low = body.lower()
    if any(b in low for b in ("cf-browser-verification", "just a moment", "turnstile", "captcha")):
        return []

    # Split cleanly by each club's injury-block
    blocks = re.split(r'<div\s+class="injury-block">', body)[1:]
    out: list[dict] = []
    for blk in blocks:
        m_title = re.search(r'<h3\s+class="injuries-title"[^>]*>(.*?)</h3>', blk, re.S)
        if not m_title:
            continue
        team_name = _strip_tags(m_title.group(1))
        if not team_name:
            continue

        row_chunks = re.split(r'<div\s+class="inj-row">', blk)[1:]
        players: list[dict] = []
        for rc in row_chunks:
            m_type = re.search(r'class="inj-type\s+([^"]+)"', rc)
            m_player = re.search(r'<span\s+class="inj-player"[^>]*>(.*?)</span>', rc, re.S)
            if not m_player:
                continue
            pname = _strip_tags(m_player.group(1))
            if not pname or pname.lower() == "name":
                continue

            m_pos = re.search(r'<span\s+class="inj-position[^"]*"[^>]*>(.*?)</span>', rc, re.S)
            m_apps = re.search(r'<span\s+class="inj-game[^"]*"[^>]*>(.*?)</span>', rc, re.S)
            m_goals = re.search(r'<span\s+class="inj-goals[^"]*"[^>]*>(.*?)</span>', rc, re.S)
            m_assists = re.search(r'<span\s+class="inj-assist[^"]*"[^>]*>(.*?)</span>', rc, re.S)
            m_info = re.search(r'<span\s+class="inj-info[^"]*"[^>]*>(.*?)</span>', rc, re.S)
            m_ret = re.search(r'<span\s+class="inj-return[^"]*"[^>]*>(.*?)</span>', rc, re.S)

            type_cls = (m_type.group(1) if m_type else "").lower()
            info_txt = _strip_tags(m_info.group(1)) if m_info else ""
            ret_txt = _strip_tags(m_ret.group(1)) if m_ret else ""
            if ret_txt == "-":
                ret_txt = ""

            if "card" in type_cls or "susp" in type_cls or "susp" in info_txt.lower() or "ban" in info_txt.lower():
                status = "suspended"
            elif "question" in type_cls or "doubt" in info_txt.lower():
                status = "doubtful"
            else:
                status = "injured"

            players.append(
                {
                    "name": pname,
                    "pos": _strip_tags(m_pos.group(1)) if m_pos else "",
                    "status": status,
                    "status_vi": _STATUS_VI[status],
                    "reason": _clean_reason(info_txt) or _STATUS_VI[status],
                    "expected_return": ret_txt,
                    "chance_pct": 50 if status == "doubtful" else 0,
                    "apps": _safe_int(_strip_tags(m_apps.group(1)) if m_apps else 0),
                    "goals": _safe_int(_strip_tags(m_goals.group(1)) if m_goals else 0),
                    "assists": _safe_int(_strip_tags(m_assists.group(1)) if m_assists else 0),
                    "source": "SportsGambler",
                }
            )
        if players:
            out.append({"league": league_code, "team": team_name, "players": players})
    return out


def _fetch_fpl_premier_league_injuries(ctx: ssl.SSLContext) -> dict[str, dict]:
    """Fetch official Premier League injury/suspension statuses from FPL bootstrap-static."""
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=12, context=ctx) as resp:
            if resp.status != 200:
                return {}
            raw = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}

    teams_by_id = {int(t["id"]): str(t.get("name") or "") for t in (raw.get("teams") or []) if "id" in t}
    pos_map = {1: "G", 2: "D", 3: "M", 4: "F"}
    by_team: dict[str, dict] = {}

    for el in (raw.get("elements") or []):
        st_code = str(el.get("status") or "").lower()
        news = str(el.get("news") or "").strip()
        if st_code not in ("i", "s", "d") or not news:
            continue
        tname = teams_by_id.get(int(el.get("team") or 0), "")
        if not tname:
            continue
        tk = team_injury_key(tname)
        if not tk:
            continue

        status = "injured" if st_code == "i" else ("suspended" if st_code == "s" else "doubtful")
        chance = el.get("chance_of_playing_next_round")
        if chance is None:
            chance_val = 0 if status in ("injured", "suspended") else 50
        else:
            chance_val = _safe_int(chance, 0)

        # Split FPL news format: "Thigh injury - Expected back 20 Dec" or "Shoulder injury - 75% chance of playing"
        reason = news
        exp_ret = ""
        if " - " in news:
            p_left, p_right = news.split(" - ", 1)
            reason = p_left.strip() or news
            p_right_s = p_right.strip()
            if "expected back" in p_right_s.lower():
                exp_ret = re.sub(r"(?i)^expected\s+back\s*", "", p_right_s).strip()
            elif "unknown" in p_right_s.lower():
                exp_ret = "Chưa rõ"
            elif "suspended until" in p_right_s.lower():
                exp_ret = re.sub(r"(?i)^suspended\s+until\s*", "", p_right_s).strip()

        first = str(el.get("first_name") or "").strip()
        second = str(el.get("second_name") or "").strip()
        web = str(el.get("web_name") or "").strip()
        disp_name = f"{first} {second}".strip() or web

        rec = by_team.setdefault(tk, {"team": tname, "leagues": ["ENG"], "players": []})
        rec["players"].append(
            {
                "name": disp_name,
                "web_name": web,
                "pos": pos_map.get(_safe_int(el.get("element_type"), 0), ""),
                "status": status,
                "status_vi": _STATUS_VI[status],
                "reason": reason,
                "expected_return": exp_ret,
                "chance_pct": chance_val,
                "apps": _safe_int(el.get("starts"), 0),
                "goals": _safe_int(el.get("goals_scored"), 0),
                "assists": _safe_int(el.get("assists"), 0),
                "source": "Official PL (FPL)",
            }
        )
    return by_team


_TRUNCATED_REASONS: dict[str, str] = {
    "cruciate ligame": "Cruciate ligament",
    "achilles tendo": "Achilles tendon",
    "abdominal musc": "Abdominal muscle",
    "collarbone fra": "Collarbone fracture",
    "hamstring injur": "Hamstring injury",
    "shoulder injur": "Shoulder injury",
    "ligament injur": "Ligament injury",
    "metatarsal fra": "Metatarsal fracture",
    "medial collater": "MCL injury",
    "anterior crucia": "ACL injury",
}


def _clean_reason(raw_reason: str) -> str:
    txt = str(raw_reason or "").strip()
    if not txt:
        return ""
    low = txt.lower()
    for prefix, full_lbl in _TRUNCATED_REASONS.items():
        if low == prefix or low.startswith(prefix):
            return full_lbl
    return txt


def _player_match_keys(name: str, extra_name: str = "") -> list[str]:
    """Generate strict matching keys including Hispanic first-surname variants."""
    keys: list[str] = []
    for raw in (name, extra_name):
        nk = _norm_text(raw)
        if not nk:
            continue
        if nk not in keys:
            keys.append(nk)
        parts = nk.split()
        if len(parts) >= 2:
            init_last = f"{parts[0][0]} {parts[-1]}"
            if init_last not in keys:
                keys.append(init_last)
            # Hispanic/Portuguese 3+ part names e.g. 'martin zubimendi ibanez' -> 'm zubimendi'
            if len(parts) >= 3 and len(parts[1]) >= 4:
                init_mid = f"{parts[0][0]} {parts[1]}"
                first_mid = f"{parts[0]} {parts[1]}"
                for kk in (first_mid, init_mid):
                    if kk not in keys:
                        keys.append(kk)
    return keys


def _semantic_digest(by_team: dict) -> str:
    canonical = {}
    for tk in sorted(by_team.keys()):
        pls = by_team[tk].get("players") or []
        canonical[tk] = [
            (p.get("name"), p.get("status"), p.get("reason"), p.get("expected_return"), p.get("chance_pct"))
            for p in pls
        ]
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sync_live_injuries(save_to_disk: bool = True) -> dict:
    """Sync live injuries & suspensions from FPL (ENG) + SportsGambler (13 leagues)."""
    ctx = _ssl_context()
    by_team: dict[str, dict] = {}
    sources_ok: list[str] = []

    # 1. Fetch SportsGambler all 13 leagues + FPL in parallel
    sg_results: list[dict] = []
    fpl_by_team: dict[str, dict] = {}

    with ThreadPoolExecutor(max_workers=7) as ex:
        f_fpl = ex.submit(_fetch_fpl_premier_league_injuries, ctx)
        sg_futs = {
            ex.submit(_parse_sportsgambler_page, code, slug, ctx): code
            for code, slug in SPORTSGAMBLER_LEAGUES
        }
        try:
            fpl_by_team = f_fpl.result(timeout=18) or {}
        except Exception:
            fpl_by_team = {}
        for fut in as_completed(sg_futs):
            try:
                rows = fut.result(timeout=18) or []
                sg_results.extend(rows)
            except Exception:
                continue

    if fpl_by_team:
        sources_ok.append("Official Premier League (FPL API)")
    if sg_results:
        sources_ok.append("SportsGambler (13 Leagues)")

    # 2. Seed with SportsGambler across all 13 leagues
    for item in sg_results:
        lg = item["league"]
        tname = item["team"]
        tk = team_injury_key(tname)
        if not tk:
            continue
        trec = by_team.setdefault(tk, {"team": tname, "leagues": [], "_pmap": {}})
        if lg not in trec["leagues"]:
            trec["leagues"].append(lg)
        pmap = trec["_pmap"]
        for p in item["players"]:
            pkeys = _player_match_keys(p["name"])
            if not pkeys:
                continue
            existing = next((pmap[k] for k in pkeys if k in pmap), None)
            if existing is None:
                p_copy = dict(p)
                for k in pkeys:
                    pmap.setdefault(k, p_copy)
            else:
                # Merge richer stats / expected return across domestic + UEFA pages
                if p.get("apps", 0) > existing.get("apps", 0):
                    existing["apps"] = p["apps"]
                    existing["goals"] = p.get("goals", existing.get("goals", 0))
                    existing["assists"] = p.get("assists", existing.get("assists", 0))
                if p.get("expected_return") and not existing.get("expected_return"):
                    existing["expected_return"] = p["expected_return"]
                if p.get("reason") and existing.get("reason") in ("", "Other", "Chấn thương"):
                    existing["reason"] = p["reason"]

    # 3. Enrich & merge Official Premier League FPL data (higher precision for PL)
    for tk, f_trec in fpl_by_team.items():
        trec = by_team.setdefault(tk, {"team": f_trec["team"], "leagues": ["ENG"], "_pmap": {}})
        if "ENG" not in trec["leagues"]:
            trec["leagues"].insert(0, "ENG")
        pmap = trec["_pmap"]
        for fp in f_trec["players"]:
            web_nm = str(fp.get("web_name") or "").strip()
            pkeys = _player_match_keys(fp["name"], web_nm)
            existing = next((pmap[k] for k in pkeys if k in pmap), None)
            if existing is None and len(_norm_text(web_nm)) >= 5:
                wnk = _norm_text(web_nm)
                for cand in pmap.values():
                    if wnk in _norm_text(cand.get("name", "")).split():
                        existing = cand
                        break
            if existing is not None:
                existing["status"] = fp["status"]
                existing["status_vi"] = fp["status_vi"]
                existing["chance_pct"] = fp["chance_pct"]
                if fp.get("reason"):
                    existing["reason"] = _clean_reason(fp["reason"])
                if fp.get("expected_return"):
                    existing["expected_return"] = fp["expected_return"]
                existing["apps"] = max(existing.get("apps", 0), fp.get("apps", 0))
                existing["goals"] = max(existing.get("goals", 0), fp.get("goals", 0))
                existing["assists"] = max(existing.get("assists", 0), fp.get("assists", 0))
                existing["source"] = "Official PL + SportsGambler"
                for k in pkeys:
                    pmap.setdefault(k, existing)
            else:
                clean_fp = {k: v for k, v in fp.items() if k != "web_name"}
                for k in pkeys:
                    pmap.setdefault(k, clean_fp)

    # 4. Finalize deduplicated & sorted player lists per club
    final_by_team: dict[str, dict] = {}
    total_players = 0
    for tk, trec in sorted(by_team.items()):
        seen_ids = set()
        plist: list[dict] = []
        for p in trec["_pmap"].values():
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            plist.append(p)
        plist.sort(key=lambda r: (_STATUS_ORDER.get(r.get("status", "injured"), 9), -int(r.get("apps") or 0), r.get("name", "")))
        if plist:
            final_by_team[tk] = {
                "team": trec["team"],
                "leagues": sorted(trec["leagues"]),
                "players": plist,
            }
            total_players += len(plist)

    # Guard: never overwrite a good cache with empty network failure
    if not final_by_team:
        return {"changed": False, "total_players": 0, "total_clubs": 0, "sources": sources_ok}

    now_utc = datetime.now(timezone.utc)
    now_vn = now_utc.astimezone(VN_TZ)
    payload = {
        "updated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_vn": now_vn.strftime("%H:%M %d/%m/%Y"),
        "sources": sources_ok,
        "summary": {
            "total_players": total_players,
            "total_clubs": len(final_by_team),
            "leagues": len({lg for v in final_by_team.values() for lg in v["leagues"]}),
        },
        "by_team": final_by_team,
    }

    changed = False
    if save_to_disk:
        PRO_DIR.mkdir(parents=True, exist_ok=True)
        old_digest = ""
        if INJURIES_CACHE_PATH.is_file():
            try:
                old_data = json.loads(INJURIES_CACHE_PATH.read_text(encoding="utf-8"))
                old_digest = _semantic_digest(old_data.get("by_team") or {})
            except Exception:
                old_digest = ""
        new_digest = _semantic_digest(final_by_team)
        if new_digest != old_digest or not INJURIES_CACHE_PATH.is_file():
            tmp_path = INJURIES_CACHE_PATH.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_path, INJURIES_CACHE_PATH)
            changed = True

    return {
        "changed": changed,
        "total_players": total_players,
        "total_clubs": len(final_by_team),
        "leagues": payload["summary"]["leagues"],
        "sources": sources_ok,
        "updated_vn": payload["updated_vn"],
    }


def _spawn_bg_refresh_if_stale(updated_utc: str) -> None:
    global _BG_REFRESH_RUNNING
    try:
        stale = True
        if updated_utc:
            dt_u = datetime.fromisoformat(updated_utc.replace("Z", "+00:00"))
            age_h = (datetime.now(timezone.utc) - dt_u).total_seconds() / 3600.0
            stale = age_h >= 6.0
        if not stale:
            return
    except Exception:
        return

    with _BG_REFRESH_LOCK:
        if _BG_REFRESH_RUNNING:
            return
        _BG_REFRESH_RUNNING = True

    def _worker():
        global _BG_REFRESH_RUNNING
        try:
            sync_live_injuries(save_to_disk=True)
        except Exception:
            pass
        finally:
            with _BG_REFRESH_LOCK:
                _BG_REFRESH_RUNNING = False

    threading.Thread(target=_worker, daemon=True, name="injury-bg-sync").start()


def _load_cache_uncached() -> dict:
    if not INJURIES_CACHE_PATH.is_file():
        return {"updated_utc": "", "updated_vn": "", "sources": [], "summary": {}, "by_team": {}}
    try:
        data = json.loads(INJURIES_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("by_team"), dict):
            return data
    except Exception:
        pass
    return {"updated_utc": "", "updated_vn": "", "sources": [], "summary": {}, "by_team": {}}


def load_live_injuries_cache(auto_refresh_if_stale: bool = True) -> dict:
    """Fast cached reader (<3 ms) for live_injuries_cache.json with non-blocking stale refresh."""
    try:
        import streamlit as st

        @st.cache_data(ttl=1800, show_spinner=False)
        def _cached_read(mtime: float) -> dict:
            return _load_cache_uncached()

        mtime = INJURIES_CACHE_PATH.stat().st_mtime if INJURIES_CACHE_PATH.is_file() else 0.0
        data = _cached_read(mtime)
    except Exception:
        data = _load_cache_uncached()

    if auto_refresh_if_stale:
        _spawn_bg_refresh_if_stale(str(data.get("updated_utc") or ""))
    return data


def get_team_injuries(team_name: str) -> list[dict]:
    """Return current injuries/suspensions for a given club name (alias-aware)."""
    tk = team_injury_key(team_name)
    if not tk:
        return []
    data = load_live_injuries_cache(auto_refresh_if_stale=True)
    by_team = data.get("by_team") or {}
    rec = by_team.get(tk)
    if rec is None:
        # Careful substring fallback for longer club names (e.g., 'sporting gijon' won't match 'sporting')
        for k, v in by_team.items():
            if len(tk) >= 5 and len(k) >= 5 and (tk == k or (tk in k and len(tk) >= len(k) - 4) or (k in tk and len(k) >= len(tk) - 4)):
                rec = v
                break
    return list((rec or {}).get("players") or [])


def get_player_injury_status(player_name: str, team_name: str = "") -> dict | None:
    """Return active injury/suspension record for a specific player (strict name matching)."""
    pnk = _norm_text(player_name)
    if not pnk:
        return None
    p_parts = pnk.split()
    p_init_sur = f"{p_parts[0][0]} {p_parts[-1]}" if len(p_parts) >= 2 else pnk

    def _matches(cand_name: str) -> bool:
        cnk = _norm_text(cand_name)
        if not cnk:
            return False
        if cnk == pnk:
            return True
        c_parts = cnk.split()
        if len(c_parts) >= 2 and len(p_parts) >= 2:
            if c_parts[-1] == p_parts[-1] and c_parts[0][0] == p_parts[0][0]:
                return True
        # Handle single-name players like "Pedri", "Gavi", "Rodri", "Vinícius"
        if len(p_parts) == 1 and len(p_parts[0]) >= 4 and p_parts[0] in c_parts:
            return True
        if len(c_parts) == 1 and len(c_parts[0]) >= 4 and c_parts[0] in p_parts:
            return True
        return False

    if team_name:
        for inj in get_team_injuries(team_name):
            if _matches(inj.get("name", "")):
                return inj

    # Fallback global scan ONLY for exact full name or unambiguous first+surname match
    data = load_live_injuries_cache(auto_refresh_if_stale=False)
    for trec in (data.get("by_team") or {}).values():
        for inj in (trec.get("players") or []):
            cnk = _norm_text(inj.get("name", ""))
            if cnk == pnk:
                return inj
            c_parts = cnk.split()
            if len(p_parts) >= 2 and len(c_parts) >= 2 and c_parts[-1] == p_parts[-1] and c_parts[0] == p_parts[0]:
                return inj
    return None


def format_injury_badge_html(inj: dict, compact: bool = True) -> str:
    """Render compact SofaScore-style HTML badge for an injury/suspension record."""
    st_code = str(inj.get("status") or "injured")
    if st_code == "suspended":
        icon, bg, border, fg = "🟥", "rgba(244,63,94,0.16)", "#F43F5E", "#FDA4AF"
        lbl = "Treo giò"
    elif st_code == "doubtful":
        icon, bg, border, fg = "⚠️", "rgba(245,158,11,0.16)", "#F59E0B", "#FCD34D"
        ch = inj.get("chance_pct")
        lbl = f"Bỏ ngỏ {ch}%" if ch not in (None, "", 0) else "Bỏ ngỏ"
    else:
        icon, bg, border, fg = "🩹", "rgba(239,68,68,0.16)", "#EF4444", "#FCA5A5"
        lbl = "Chấn thương"

    reason = str(inj.get("reason") or "").strip()
    ret = str(inj.get("expected_return") or "").strip()
    if compact:
        extra = f" · {ret}" if ret and ret != "Chưa rõ" else ""
        text = f"{icon} {lbl}{extra}"
    else:
        bits = [lbl]
        if reason and reason.lower() not in (lbl.lower(), "other"):
            bits.append(reason)
        if ret:
            bits.append(f"Dự kiến: {ret}")
        text = f"{icon} " + " · ".join(bits)

    return (
        f'<span style="display:inline-flex;align-items:center;gap:4px;background:{bg};'
        f'border:1px solid {border};color:{fg};font-size:11px;font-weight:800;'
        f'padding:2px 7px;border-radius:999px;white-space:nowrap;">{html.escape(text)}</span>'
    )


def compute_team_injury_severity(players: list[dict]) -> dict:
    """Estimate suggested attack/defense impact (%) from missing starters for What-If guidance."""
    att_drop = 0.0
    def_drop = 0.0
    key_missing = 0
    for p in players:
        st_code = str(p.get("status") or "injured")
        w_status = 1.0 if st_code in ("injured", "suspended") else 0.35
        apps = int(p.get("apps") or 0)
        goals = int(p.get("goals") or 0)
        assists = int(p.get("assists") or 0)
        # Regular starter weight
        is_key = apps >= 5 or (goals + assists) >= 2
        if is_key:
            key_missing += 1
        base_w = (3.5 if is_key else 1.2) * w_status
        pos = str(p.get("pos") or "").upper()
        if pos in ("F", "FW", "ST", "W"):
            att_drop += base_w + min(3.0, (goals + assists) * 0.45) * w_status
        elif pos in ("G", "GK", "D", "DF"):
            def_drop += base_w * 1.1
        else:
            att_drop += base_w * 0.65 + min(2.0, (goals + assists) * 0.35) * w_status
            def_drop += base_w * 0.55

    # Round to nearest 5% matching What-If slider step, capped at -25%
    att_pct = -min(25, int(round(att_drop / 5.0) * 5))
    def_pct = -min(25, int(round(def_drop / 5.0) * 5))
    return {
        "total_absent": len(players),
        "key_missing": key_missing,
        "suggested_att_mod": att_pct,
        "suggested_def_mod": def_pct,
    }


if __name__ == "__main__":
    res = sync_live_injuries(save_to_disk=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))
