"""
Bridge linking every match on the Real-Time Daily Schedule (`ws_today`) into the
full 6-tab NCKH TUD65 Match Center (`ws_match`): Lineups/Ratings, Stats, Shot Map,
Player Heat/Pass Map, Passing Network, and AI/Live Timeline.
"""

from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import random
import re
import threading
import time as _time
import unicodedata as _ud
import urllib.request

import pandas as pd
import streamlit as st

from build_pro_analytics_store import clean_club_name
from prematch_research import _safe_float, _team_alias_key
from pro_features import _map_opta_tactical_pos


_STANDARD_4231_SLOTS = [
    ("Goalkeeper", 1),
    ("Right Back", 2),
    ("Right Center Back", 4),
    ("Left Center Back", 5),
    ("Left Back", 3),
    ("Right Defensive Midfield", 6),
    ("Left Defensive Midfield", 8),
    ("Right Wing", 7),
    ("Center Attacking Midfield", 10),
    ("Left Wing", 11),
    ("Center Forward", 9),
]

_SB_ANCHOR_COORDS = {
    "Goalkeeper": (9.0, 40.0),
    "Right Back": (31.0, 68.0),
    "Left Back": (31.0, 12.0),
    "Right Wing Back": (44.0, 71.0),
    "Left Wing Back": (44.0, 9.0),
    "Right Center Back": (26.0, 52.0),
    "Left Center Back": (26.0, 28.0),
    "Center Back": (24.0, 40.0),
    "Center Defensive Midfield": (46.0, 40.0),
    "Right Defensive Midfield": (47.0, 51.0),
    "Left Defensive Midfield": (47.0, 29.0),
    "Right Midfield": (62.0, 67.0),
    "Left Midfield": (62.0, 13.0),
    "Right Center Midfield": (59.0, 54.0),
    "Left Center Midfield": (59.0, 26.0),
    "Center Midfield": (58.0, 40.0),
    "Center Attacking Midfield": (76.0, 40.0),
    "Right Attacking Midfield": (76.0, 56.0),
    "Left Attacking Midfield": (76.0, 24.0),
    "Right Wing": (88.0, 65.0),
    "Left Wing": (88.0, 15.0),
    "Right Center Forward": (94.0, 51.0),
    "Left Center Forward": (94.0, 29.0),
    "Center Forward": (96.0, 40.0),
    "Second Striker": (86.0, 40.0),
    "Secondary Striker": (86.0, 40.0),
}

_ESPN_POS_MAP = {
    "G": "Goalkeeper", "GK": "Goalkeeper",
    "RB": "Right Back", "LB": "Left Back",
    "RWB": "Right Wing Back", "LWB": "Left Wing Back",
    "CD-R": "Right Center Back", "RCB": "Right Center Back", "D-R": "Right Center Back",
    "CD-L": "Left Center Back", "LCB": "Left Center Back", "D-L": "Left Center Back",
    "CD": "Center Back", "CB": "Center Back", "D": "Center Back",
    "DM": "Center Defensive Midfield", "CDM": "Center Defensive Midfield",
    "DM-L": "Left Defensive Midfield", "LDM": "Left Defensive Midfield",
    "DM-R": "Right Defensive Midfield", "RDM": "Right Defensive Midfield",
    "LM": "Left Midfield", "RM": "Right Midfield",
    "CM-L": "Left Center Midfield", "LCM": "Left Center Midfield",
    "CM-R": "Right Center Midfield", "RCM": "Right Center Midfield",
    "CM": "Center Midfield", "M": "Center Midfield",
    "AM": "Center Attacking Midfield", "CAM": "Center Attacking Midfield",
    "AM-L": "Left Wing", "LAM": "Left Wing", "LW": "Left Wing", "LF": "Left Wing",
    "AM-R": "Right Wing", "RAM": "Right Wing", "RW": "Right Wing", "RF": "Right Wing",
    "F": "Center Forward", "CF": "Center Forward", "ST": "Center Forward",
}


_SUB_PLACEHOLDER_POS = {"", "SUB", "SUBSTITUTE", "RES", "RESERVE", "BENCH", "NAN", "NONE"}


def _map_espn_pos_to_sb(pos_abbr: str) -> str:
    p = str(pos_abbr or "").strip().upper()
    if p in _SUB_PLACEHOLDER_POS:
        return ""
    if p in _ESPN_POS_MAP:
        return _ESPN_POS_MAP[p]
    if p.startswith("G"):
        return "Goalkeeper"
    if "D" in p or "B" in p:
        if "L" in p:
            return "Left Back"
        if "R" in p:
            return "Right Back"
        return "Center Back"
    if any(k in p for k in ("F", "W", "S")):
        if "L" in p:
            return "Left Wing"
        if "R" in p:
            return "Right Wing"
        return "Center Forward"
    if "L" in p:
        return "Left Center Midfield"
    if "R" in p:
        return "Right Center Midfield"
    return "Center Midfield"


_POS_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _pos_norm_name(text: str) -> str:
    if not text:
        return ""
    raw = str(text)
    if raw.isascii():
        return _POS_NON_ALNUM_RE.sub(" ", raw.lower()).strip()
    decomposed = _ud.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii").lower()
    return _POS_NON_ALNUM_RE.sub(" ", decomposed).strip()


@st.cache_resource(show_spinner=False)
def _load_player_position_index(sample_dir: str) -> dict:
    """Fast O(1) lookup index of primary playing positions from 2025/26-2026/27 Opta lineups."""
    cnt_exact: dict[str, Counter] = defaultdict(Counter)
    cnt_init: dict[str, Counter] = defaultdict(Counter)
    cnt_club_last: dict[tuple[str, str], Counter] = defaultdict(Counter)
    cnt_last: dict[str, Counter] = defaultdict(Counter)

    paths = [
        os.path.join(sample_dir, "opta_modern", "modern_lineups.parquet"),
        os.path.join(sample_dir, "opta_ucl", "ucl_lineups.parquet"),
    ]
    for p_path in paths:
        if not os.path.isfile(p_path):
            continue
        try:
            df = pd.read_parquet(p_path, columns=["player_name", "team_name", "position", "position_side"])
        except Exception:
            continue
        if df.empty:
            continue
        for pn, tn, pos, side in zip(
            df["player_name"].tolist(),
            df["team_name"].tolist(),
            df["position"].fillna("").tolist(),
            df["position_side"].fillna("").tolist(),
        ):
            pos_s = str(pos or "").strip()
            if not pos_s or pos_s.upper() in _SUB_PLACEHOLDER_POS:
                continue
            k = _pos_norm_name(pn)
            if not k:
                continue
            sb_pos = _map_opta_tactical_pos(pos_s, str(side or "").strip())
            if not sb_pos:
                continue
            cnt_exact[k][sb_pos] += 1
            parts = k.split()
            tk = _team_alias_key(tn)
            if parts:
                last_tok = parts[-1]
                if len(parts) >= 2:
                    cnt_init[f"{parts[0][0]} {' '.join(parts[1:])}"][sb_pos] += 1
                    if len(parts) >= 3:
                        cnt_init[" ".join(parts[1:])][sb_pos] += 1
                        cnt_init[f"{parts[0][0]} {last_tok}"][sb_pos] += 1
                if tk:
                    cnt_club_last[(tk, last_tok)][sb_pos] += 1
                cnt_last[last_tok][sb_pos] += 1

    # Secondary historical & global fallback sources (WC2018, 13-league live injuries, FIFA 18k DB)
    sec_exact: dict[str, str] = {}
    sec_club_last: dict[tuple[str, str], str] = {}

    wc_pq = os.path.join(sample_dir, "pro_analytics", "wc2018_events.parquet")
    if os.path.isfile(wc_pq):
        try:
            wdf = pd.read_parquet(wc_pq, columns=["player_name", "position_name"]).dropna(subset=["player_name", "position_name"])
            if not wdf.empty:
                # Aggregate ~200k event rows down to ~900 unique (player, position) counts before Python loop!
                vc = wdf.groupby(["player_name", "position_name"], sort=False).size()
                wc_cnt: dict[str, Counter] = defaultdict(Counter)
                for (pn, pos), cnt in vc.items():
                    ps = str(pos or "").strip()
                    if not ps or ps.upper() in _SUB_PLACEHOLDER_POS:
                        continue
                    k = _pos_norm_name(pn)
                    if k:
                        wc_cnt[k][ps] += int(cnt)
                for k, c in wc_cnt.items():
                    sec_exact.setdefault(k, c.most_common(1)[0][0])
        except Exception:
            pass

    inj_json = os.path.join(sample_dir, "pro_analytics", "live_injuries_cache.json")
    if os.path.isfile(inj_json):
        try:
            with open(inj_json, "r", encoding="utf-8") as fh:
                inj_d = json.load(fh)
            for team_k, plist in (inj_d.get("by_team") or {}).items():
                if not isinstance(plist, list):
                    continue
                tk_i = _team_alias_key(team_k)
                for rec in plist:
                    if not isinstance(rec, dict):
                        continue
                    ps = str(rec.get("pos") or "").strip()
                    if not ps or ps.upper() in _SUB_PLACEHOLDER_POS:
                        continue
                    k = _pos_norm_name(rec.get("name", ""))
                    if k:
                        sec_exact.setdefault(k, ps)
                        parts_i = k.split()
                        if tk_i and parts_i:
                            sec_club_last.setdefault((tk_i, parts_i[-1]), ps)
        except Exception:
            pass

    fifa_csv = os.path.join(os.path.dirname(sample_dir), "fifa18_complete_dataset.csv")
    if os.path.isfile(fifa_csv):
        try:
            fdf = pd.read_csv(fifa_csv, usecols=["Name", "Club", "Preferred Positions"])
            for pn, cl, pp in zip(
                fdf["Name"].fillna("").tolist(),
                fdf["Club"].fillna("").tolist(),
                fdf["Preferred Positions"].fillna("").tolist(),
            ):
                p_tok = str(pp or "").strip().split()
                if not p_tok:
                    continue
                pos_first = p_tok[0].upper()
                k = _pos_norm_name(pn)
                if not k:
                    continue
                sec_exact.setdefault(k, pos_first)
                parts_f = k.split()
                tk_f = _team_alias_key(cl)
                if tk_f and parts_f:
                    sec_club_last.setdefault((tk_f, parts_f[-1]), pos_first)
        except Exception:
            pass

    return {
        "exact": {k: c.most_common(1)[0][0] for k, c in cnt_exact.items()},
        "init": {k: c.most_common(1)[0][0] for k, c in cnt_init.items()},
        "club_last": {k: c.most_common(1)[0][0] for k, c in cnt_club_last.items()},
        "last": {k: c.most_common(1)[0][0] for k, c in cnt_last.items()},
        "sec_exact": sec_exact,
        "sec_club_last": sec_club_last,
    }


_ESPN_ROSTER_POS_LOCK = threading.Lock()
_ESPN_ROSTER_POS_CACHE: "OrderedDict[tuple[str, str], tuple[float, dict[str, str]]]" = OrderedDict()
_ESPN_ROSTER_POS_TTL = 86400.0


def fetch_espn_team_roster_positions(espn_slug: str, team_id: str, timeout: float = 1.2) -> dict[str, str]:
    """Fetch & cache (24h) real playing positions for every squad member from ESPN Team Roster API."""
    slug = str(espn_slug or "").strip()
    tid = str(team_id or "").strip()
    if not slug or not tid:
        return {}
    ck = (slug, tid)
    now_m = _time.monotonic()
    with _ESPN_ROSTER_POS_LOCK:
        hit = _ESPN_ROSTER_POS_CACHE.get(ck)
        if hit is not None and (now_m - hit[0]) <= _ESPN_ROSTER_POS_TTL:
            _ESPN_ROSTER_POS_CACHE.move_to_end(ck)
            return hit[1]

    pos_map: dict[str, str] = {}
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{tid}/roster"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        for ath in (raw.get("athletes") or []):
            if not isinstance(ath, dict):
                continue
            pos_obj = ath.get("position") or {}
            pos_name = str(pos_obj.get("displayName") or pos_obj.get("name") or pos_obj.get("abbreviation") or "").strip()
            if not pos_name or pos_name.upper() in _SUB_PLACEHOLDER_POS:
                continue
            for nm_field in ("displayName", "fullName", "shortName"):
                k = _pos_norm_name(ath.get(nm_field, ""))
                if k:
                    pos_map.setdefault(k, pos_name)
                    parts = k.split()
                    if len(parts) >= 2:
                        pos_map.setdefault(f"{parts[0][0]} {' '.join(parts[1:])}", pos_name)
                        pos_map.setdefault(f"{parts[0][0]} {parts[-1]}", pos_name)
                    if parts and len(parts[-1]) >= 4:
                        pos_map.setdefault(f"__last__:{parts[-1]}", pos_name)
    except Exception:
        pass

    with _ESPN_ROSTER_POS_LOCK:
        _ESPN_ROSTER_POS_CACHE[ck] = (_time.monotonic(), pos_map)
        _ESPN_ROSTER_POS_CACHE.move_to_end(ck)
        while len(_ESPN_ROSTER_POS_CACHE) > 256:
            _ESPN_ROSTER_POS_CACHE.popitem(last=False)
    return pos_map


def _lookup_in_espn_roster_map(player_name: str, espn_pos_map: dict[str, str] | None) -> str:
    if not espn_pos_map:
        return ""
    k = _pos_norm_name(player_name)
    if not k:
        return ""
    hit = espn_pos_map.get(k)
    if hit:
        return hit
    parts = k.split()
    if len(parts) >= 2:
        for cand in (f"{parts[0][0]} {' '.join(parts[1:])}", f"{parts[0][0]} {parts[-1]}"):
            hit = espn_pos_map.get(cand)
            if hit:
                return hit
    if parts and len(parts[-1]) >= 4:
        return espn_pos_map.get(f"__last__:{parts[-1]}", "")
    return ""


def lookup_player_position_sb(
    player_name: str,
    team_name: str = "",
    sample_dir: str = "",
    espn_pos_map: dict[str, str] | None = None,
) -> str:
    """Resolve a player's real playing position across Opta, WC2018, 13-league injuries, FIFA, & ESPN Team Roster."""
    k = _pos_norm_name(player_name)
    if not k:
        return ""
    if not sample_dir:
        sample_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")
    idx = _load_player_position_index(sample_dir)

    hit = idx["exact"].get(k)
    if hit:
        return hit

    parts = k.split()
    tk = _team_alias_key(team_name) if team_name else ""
    if len(parts) >= 2:
        init_rest = f"{parts[0][0]} {' '.join(parts[1:])}"
        hit = idx["exact"].get(init_rest) or idx["init"].get(init_rest)
        if hit:
            return hit
        if len(parts) >= 3:
            for cand in (" ".join(parts[1:]), f"{parts[0][0]} {parts[-1]}"):
                hit = idx["exact"].get(cand) or idx["init"].get(cand)
                if hit:
                    return hit

    if parts:
        last_tok = parts[-1]
        if tk:
            hit = idx["club_last"].get((tk, last_tok))
            if hit:
                return hit
            for (ck, lt), val in idx["club_last"].items():
                if lt == last_tok and (tk in ck or ck in tk):
                    return val

    # Check ESPN live team roster map BEFORE loose global surname matches (100% accurate for the current club!)
    espn_hit = _lookup_in_espn_roster_map(player_name, espn_pos_map)
    if espn_hit:
        return espn_hit

    # Check WC2018 / 13-league injuries / FIFA exact & (club, surname)
    sec_hit = idx["sec_exact"].get(k)
    if sec_hit:
        return sec_hit
    if parts and tk:
        sec_cl = idx["sec_club_last"].get((tk, parts[-1]))
        if sec_cl:
            return sec_cl

    # Final fallback: Opta surname match for distinctive surnames (>=4 chars)
    if parts and len(parts[-1]) >= 4:
        hit = idx["last"].get(parts[-1])
        if hit:
            return hit
    return ""


_POS_VI_LABELS = {
    "goalkeeper": "Thủ môn (GK)",
    "gk": "Thủ môn (GK)",
    "right back": "Hậu vệ phải (RB)",
    "rb": "Hậu vệ phải (RB)",
    "left back": "Hậu vệ trái (LB)",
    "lb": "Hậu vệ trái (LB)",
    "right wing back": "Hậu vệ biên phải (RWB)",
    "rwb": "Hậu vệ biên phải (RWB)",
    "left wing back": "Hậu vệ biên trái (LWB)",
    "lwb": "Hậu vệ biên trái (LWB)",
    "wing back": "Hậu vệ biên (WB)",
    "center back": "Trung vệ (CB)",
    "centre back": "Trung vệ (CB)",
    "right center back": "Trung vệ (CB)",
    "left center back": "Trung vệ (CB)",
    "cb": "Trung vệ (CB)",
    "rcb": "Trung vệ (CB)",
    "lcb": "Trung vệ (CB)",
    "defender": "Hậu vệ (DF)",
    "df": "Hậu vệ (DF)",
    "center defensive midfield": "Tiền vệ trụ (CDM)",
    "right defensive midfield": "Tiền vệ trụ (CDM)",
    "left defensive midfield": "Tiền vệ trụ (CDM)",
    "defensive midfielder": "Tiền vệ trụ (CDM)",
    "cdm": "Tiền vệ trụ (CDM)",
    "dm": "Tiền vệ trụ (CDM)",
    "center midfield": "Tiền vệ trung tâm (CM)",
    "right center midfield": "Tiền vệ trung tâm (CM)",
    "left center midfield": "Tiền vệ trung tâm (CM)",
    "midfielder": "Tiền vệ (CM)",
    "cm": "Tiền vệ trung tâm (CM)",
    "mf": "Tiền vệ (MF)",
    "right midfield": "Tiền vệ phải (RM)",
    "rm": "Tiền vệ phải (RM)",
    "left midfield": "Tiền vệ trái (LM)",
    "lm": "Tiền vệ trái (LM)",
    "center attacking midfield": "Tiền vệ công (CAM)",
    "right attacking midfield": "Tiền vệ công (CAM)",
    "left attacking midfield": "Tiền vệ công (CAM)",
    "attacking midfielder": "Tiền vệ công (CAM)",
    "cam": "Tiền vệ công (CAM)",
    "am": "Tiền vệ công (CAM)",
    "right wing": "Tiền đạo cánh phải (RW)",
    "rw": "Tiền đạo cánh phải (RW)",
    "rf": "Tiền đạo cánh phải (RW)",
    "left wing": "Tiền đạo cánh trái (LW)",
    "lw": "Tiền đạo cánh trái (LW)",
    "lf": "Tiền đạo cánh trái (LW)",
    "second striker": "Hộ công (SS)",
    "secondary striker": "Hộ công (SS)",
    "ss": "Hộ công (SS)",
    "center forward": "Trung phong (ST)",
    "right center forward": "Trung phong (ST)",
    "left center forward": "Trung phong (ST)",
    "striker": "Trung phong (ST)",
    "forward": "Tiền đạo (FW)",
    "cf": "Trung phong (ST)",
    "st": "Trung phong (ST)",
    "fw": "Tiền đạo (FW)",
}


def format_position_vi(raw_pos: str) -> str:
    """Format a canonical/FIFA/ESPN position string into a crisp Vietnamese + code label."""
    s = str(raw_pos or "").strip()
    if not s or s.upper() in _SUB_PLACEHOLDER_POS:
        return ""
    low = s.lower().strip()
    if low in _POS_VI_LABELS:
        return _POS_VI_LABELS[low]
    # Handle space-separated FIFA preferred positions like "CDM CM" -> take primary token
    first_tok = low.split()[0]
    if first_tok in _POS_VI_LABELS:
        return _POS_VI_LABELS[first_tok]
    mapped = _map_espn_pos_to_sb(s)
    if mapped and mapped.lower() in _POS_VI_LABELS:
        return _POS_VI_LABELS[mapped.lower()]
    return s


def _build_fallback_xi(team_name: str) -> dict:
    short_t = str(team_name or "Team").strip()
    starters = []
    for idx, (pos_name, num) in enumerate(_STANDARD_4231_SLOTS):
        label_map = {
            "Goalkeeper": "Thủ môn",
            "Right Back": "Hậu vệ phải",
            "Right Center Back": "Trung vệ lệch phải",
            "Left Center Back": "Trung vệ lệch trái",
            "Left Back": "Hậu vệ trái",
            "Right Defensive Midfield": "Tiền vệ trụ phải",
            "Left Defensive Midfield": "Tiền vệ trụ trái",
            "Right Wing": "Cánh phải",
            "Center Attacking Midfield": "Tiền vệ công",
            "Left Wing": "Cánh trái",
            "Center Forward": "Trung phong",
        }
        starters.append({
            "name": f"{label_map.get(pos_name, f'Cầu thủ {idx+1}')} ({short_t})",
            "position": pos_name,
            "jersey_number": num,
        })
    bench = [
        {"name": f"Dự bị Thủ môn ({short_t})", "position": "Goalkeeper", "jersey_number": 13},
        {"name": f"Dự bị Hậu vệ ({short_t})", "position": "Center Back", "jersey_number": 15},
        {"name": f"Dự bị Tiền vệ ({short_t})", "position": "Center Midfield", "jersey_number": 16},
        {"name": f"Dự bị Tiền đạo ({short_t})", "position": "Center Forward", "jersey_number": 19},
    ]
    return {"formation": "4-2-3-1", "starters": starters, "bench": bench}


@st.cache_resource(show_spinner=False)
def _load_latest_club_xi_index(sample_dir: str) -> dict:
    """Index latest real starting XI & bench per club from 2026/27 Opta lineups parquets."""
    index: dict[str, dict] = {}
    paths = [
        os.path.join(sample_dir, "opta_modern", "modern_lineups.parquet"),
        os.path.join(sample_dir, "opta_ucl", "ucl_lineups.parquet"),
    ]
    for p_path in paths:
        if not os.path.isfile(p_path):
            continue
        try:
            cols = [
                "match_id", "match_date", "team_name", "player_name",
                "position", "position_side", "formation_place", "shirt_number", "is_starter",
            ]
            df = pd.read_parquet(p_path, columns=cols)
        except Exception:
            try:
                df = pd.read_parquet(p_path)
            except Exception:
                continue
        if df.empty or "team_name" not in df.columns or "match_id" not in df.columns:
            continue

        df = df[df["team_name"].notna() & df["player_name"].notna()].copy()
        if "match_date" not in df.columns:
            df["match_date"] = "2025-01-01"
        df["match_date"] = df["match_date"].astype(str).str.slice(0, 10)

        latest_pairs = (
            df[["team_name", "match_date", "match_id"]]
            .drop_duplicates()
            .sort_values(["match_date", "match_id"])
            .groupby("team_name", sort=False)
            .tail(1)
        )
        latest_df = df.merge(
            latest_pairs[["team_name", "match_id"]],
            on=["team_name", "match_id"],
            how="inner",
        )
        latest_df["_fp"] = pd.to_numeric(latest_df.get("formation_place"), errors="coerce").fillna(99)
        latest_df["_gk"] = latest_df["position"].astype(str).str.lower().str.contains("goalkeeper", na=False)
        latest_df["_st"] = latest_df["is_starter"].fillna(False).astype(bool)

        for raw_tname, grp in latest_df.groupby("team_name", sort=False):
            cleaned_t = clean_club_name(str(raw_tname))
            keys = [k for k in {_team_alias_key(cleaned_t), _team_alias_key(str(raw_tname))} if k]
            if not keys or all(k in index for k in keys):
                continue

            g_sorted = grp.sort_values(by=["_st", "_gk", "_fp"], ascending=[False, False, True])
            starters, bench = [], []
            seen_names = set()
            for _, r in g_sorted.iterrows():
                pname = str(r.get("player_name") or "").strip()
                if not pname or pname in seen_names:
                    continue
                seen_names.add(pname)
                sb_pos = _map_opta_tactical_pos(r.get("position"), r.get("position_side"))
                shirt = pd.to_numeric(r.get("shirt_number"), errors="coerce")
                jersey = int(shirt) if pd.notna(shirt) and shirt > 0 else ""
                item = {
                    "name": pname,
                    "position": sb_pos or ("Goalkeeper" if len(starters) == 0 else "Center Midfield"),
                    "jersey_number": jersey,
                }
                if bool(r.get("_st")) and len(starters) < 11:
                    starters.append(item)
                else:
                    bench.append(item)

            if len(starters) >= 7:
                entry = {"formation": "", "starters": starters[:11], "bench": bench[:10]}
                for k in keys:
                    if k not in index:
                        index[k] = entry

    return index


def _find_club_xi(xi_index: dict, team_name: str) -> dict:
    for cand in (team_name, clean_club_name(team_name)):
        k = _team_alias_key(cand)
        if k and k in xi_index:
            return xi_index[k]
    return _build_fallback_xi(team_name)


def _match_player_name(target: str, pool: list[str]) -> str:
    t_low = str(target or "").strip().lower()
    if not t_low:
        return ""
    for p in pool:
        if p.lower() == t_low:
            return p
    t_parts = [w for w in t_low.replace(".", "").split() if len(w) > 1]
    if t_parts:
        last = t_parts[-1]
        for p in pool:
            if last in p.lower():
                return p
    return ""


def _roster_to_lineup_and_squad(
    espn_roster: dict | None,
    fallback_team_name: str,
    xi_index: dict,
    sample_dir: str = "",
    espn_pos_map: dict[str, str] | None = None,
):
    if espn_roster and (espn_roster.get("starters") or []):
        starters = []
        squad_players = []
        for idx, p in enumerate(espn_roster.get("starters") or []):
            pname = str(p.get("name") or p.get("short_name") or "").strip()
            if not pname:
                continue
            sb_pos = _map_espn_pos_to_sb(p.get("pos", "")) or lookup_player_position_sb(
                pname, fallback_team_name, sample_dir, espn_pos_map=espn_pos_map
            ) or "Center Midfield"
            jersey = int(p["jersey"]) if str(p.get("jersey", "")).isdigit() else ""
            starters.append({"name": pname, "position": sb_pos, "jersey_number": jersey})
            squad_players.append({
                "name": pname,
                "nickname": pname,
                "jersey_number": jersey,
                "position": sb_pos,
                "started": True,
                "entered": False,
                "left": bool(p.get("subbed_out")),
                "injured_on_exit": False,
                "minute_in": None,
                "minute_out": "65:00" if p.get("subbed_out") else None,
                "_espn": p,
            })
        for p in (espn_roster.get("bench") or []):
            pname = str(p.get("name") or p.get("short_name") or "").strip()
            if not pname:
                continue
            sb_pos = _map_espn_pos_to_sb(p.get("pos", "")) or lookup_player_position_sb(
                pname, fallback_team_name, sample_dir, espn_pos_map=espn_pos_map
            )
            jersey = int(p["jersey"]) if str(p.get("jersey", "")).isdigit() else ""
            entered = bool(p.get("subbed_in"))
            squad_players.append({
                "name": pname,
                "nickname": pname,
                "jersey_number": jersey,
                "position": sb_pos,
                "started": False,
                "entered": entered,
                "left": False,
                "injured_on_exit": False,
                "minute_in": "65:00" if entered else None,
                "minute_out": None,
                "_espn": p,
            })
        return (
            {"formation": str(espn_roster.get("formation") or ""), "players": starters[:11]},
            {"players": squad_players},
        )

    fb = _find_club_xi(xi_index, fallback_team_name)
    starters = list(fb["starters"])
    squad_players = [
        {
            "name": p["name"],
            "nickname": p["name"],
            "jersey_number": p.get("jersey_number", ""),
            "position": p["position"],
            "started": True,
            "entered": False,
            "left": False,
            "injured_on_exit": False,
            "minute_in": None,
            "minute_out": None,
        }
        for p in starters
    ] + [
        {
            "name": p["name"],
            "nickname": p["name"],
            "jersey_number": p.get("jersey_number", ""),
            "position": p["position"],
            "started": False,
            "entered": False,
            "left": False,
            "injured_on_exit": False,
            "minute_in": None,
            "minute_out": None,
        }
        for p in fb.get("bench", [])
    ]
    return {"formation": fb.get("formation", ""), "players": starters}, {"players": squad_players}


def _anchor_for_pos(sb_pos: str, idx: int) -> tuple[float, float]:
    if sb_pos in _SB_ANCHOR_COORDS:
        return _SB_ANCHOR_COORDS[sb_pos]
    if idx == 0:
        return (9.0, 40.0)
    if idx <= 4:
        return (28.0, 14.0 + (idx - 1) * 17.0)
    if idx <= 7:
        return (56.0, 20.0 + (idx - 5) * 20.0)
    return (86.0, 18.0 + (idx - 8) * 22.0)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _make_event_row(
    match_id: str,
    minute: int,
    second: int,
    team_name: str,
    player_name: str,
    pos_name: str,
    ev_type: str,
    lx: float,
    ly: float,
    **extra,
) -> dict:
    period = 1 if minute <= 45 else 2
    row = {
        "match_id": match_id,
        "minute": int(minute),
        "second": int(second),
        "period": period,
        "timestamp": f"00:{int(minute) % 60:02d}:{int(second) % 60:02d}",
        "team_name": team_name,
        "player_name": player_name,
        "position_name": pos_name,
        "type_name": ev_type,
        "location_x": round(_clamp(lx, 1.0, 119.0), 2),
        "location_y": round(_clamp(ly, 2.0, 78.0), 2),
        "pass_recipient_name": extra.get("pass_recipient_name", ""),
        "pass_outcome_name": extra.get("pass_outcome_name", ""),
        "pass_end_location_x": extra.get("pass_end_location_x"),
        "pass_end_location_y": extra.get("pass_end_location_y"),
        "pass_length": extra.get("pass_length"),
        "pass_cross": int(extra.get("pass_cross", 0)),
        "pass_through_ball": int(extra.get("pass_through_ball", 0)),
        "pass_switch": int(extra.get("pass_switch", 0)),
        "pass_shot_assist": int(extra.get("pass_shot_assist", 0)),
        "pass_goal_assist": int(extra.get("pass_goal_assist", 0)),
        "shot_outcome_name": extra.get("shot_outcome_name", ""),
        "shot_statsbomb_xg": extra.get("shot_statsbomb_xg"),
        "shot_type_name": extra.get("shot_type_name", ""),
        "shot_body_part_name": extra.get("shot_body_part_name", ""),
        "dribble_outcome_name": extra.get("dribble_outcome_name", ""),
        "card_name": extra.get("card_name", ""),
        "substitution_replacement_name": extra.get("substitution_replacement_name", ""),
        "substitution_outcome_name": extra.get("substitution_outcome_name", ""),
        "gk_type_name": extra.get("gk_type_name", ""),
        "gk_outcome_name": extra.get("gk_outcome_name", ""),
        "carry_distance": 0.0,
        "under_pressure": 0,
        "possession": None,
        "possession_team": team_name,
    }
    return row


def _parse_live_clock_minute(status_detail: str, state: str, key_events: list | None = None) -> int:
    """Extract current elapsed match minute (1..120) so live matches never display future minutes or 90' at 24'."""
    st = str(state or "").lower()
    sd = str(status_detail or "").strip().upper()
    if st == "pre":
        return 90
    if st == "post":
        return 120 if ("AET" in sd or "ET" in sd or "PEN" in sd) else 90
    if sd in ("HT", "HALF", "HALFTIME"):
        return 45
    m_num = re.search(r"(\d+)", sd)
    if m_num:
        return max(1, min(125, int(m_num.group(1))))
    if key_events:
        mx = 0
        for ke in key_events:
            mm, _ = _parse_goal_minute(ke.get("clock"))
            if mm > mx:
                mx = mm
        if mx > 0:
            return max(1, min(125, mx))
    return 45


def _distribute_exact_xg(n_goals: int, shot_outcomes: list[str], target_xg: float, rng: random.Random) -> tuple[list[float], list[float]]:
    """Generate per-shot xG values whose rounded sum equals round(target_xg, 2) with 0.00 drift."""
    n_rem = len(shot_outcomes)
    n_tot = n_goals + n_rem
    if n_tot <= 0:
        return [], []
    tgt = max(0.0, round(float(target_xg), 2))
    if tgt <= 0.0:
        return [0.0] * n_goals, [0.0] * n_rem

    raw_w: list[float] = []
    for _ in range(n_goals):
        raw_w.append(rng.uniform(0.28, 0.56))
    for s_out in shot_outcomes:
        if s_out == "Saved":
            raw_w.append(rng.uniform(0.11, 0.24))
        elif s_out == "Blocked":
            raw_w.append(rng.uniform(0.04, 0.11))
        else:
            raw_w.append(rng.uniform(0.03, 0.13))

    w_sum = sum(raw_w) or 1.0
    vals = [round(_clamp(tgt * (w / w_sum), 0.01, 0.94), 2) for w in raw_w]

    # Reconcile any rounding/clamping residual exactly onto eligible shots so sum == tgt to 2 decimals
    diff_cents = int(round((tgt - sum(vals)) * 100))
    order = sorted(range(n_tot), key=lambda i: vals[i], reverse=(diff_cents < 0))
    guard = 0
    while diff_cents != 0 and guard < 400:
        progressed = False
        for idx in order:
            if diff_cents == 0:
                break
            cur_c = int(round(vals[idx] * 100))
            if diff_cents > 0 and cur_c < 95:
                step = min(diff_cents, 95 - cur_c)
                vals[idx] = round((cur_c + step) / 100.0, 2)
                diff_cents -= step
                progressed = True
            elif diff_cents < 0 and cur_c > 1:
                step = min(-diff_cents, cur_c - 1)
                vals[idx] = round((cur_c - step) / 100.0, 2)
                diff_cents += step
                progressed = True
        if not progressed:
            break
        guard += 1

    return vals[:n_goals], vals[n_goals:]


def _synthesize_match_events(
    match_id: str,
    home_team: str,
    away_team: str,
    custom_lineups: dict,
    match_squads: dict,
    stats_dict: dict,
    goals_list: list,
    details_list: list,
    seed_key: str,
    max_minute: int = 90,
) -> pd.DataFrame:
    """Deterministically build 34-column match_events with exact 1-to-1 consistency across shots, xG, passes,
    key passes, assists, own goals, cards, fouls, saves, substitute scorers, and live clock bounds."""
    seed_int = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    rows: list[dict] = []
    max_m = max(1, min(125, int(max_minute or 90)))

    details_by_team = {home_team: [], away_team: []}
    for d in (details_list or []):
        tn = str(d.get("team_name") or "")
        if tn == home_team:
            details_by_team[home_team].append(d)
        elif tn == away_team:
            details_by_team[away_team].append(d)

    goals_by_team = {home_team: [], away_team: []}
    for g in (goals_list or []):
        tn = str(g.get("team") or "")
        if tn == home_team:
            goals_by_team[home_team].append(g)
        elif tn == away_team:
            goals_by_team[away_team].append(g)

    # Pre-index full rosters for both teams so Own Goals can attribute accurately to the defending player
    team_rosters_all: dict[str, list[str]] = {}
    for tn_i in (home_team, away_team):
        st_i = [p["name"] for p in ((custom_lineups.get(tn_i) or {}).get("players") or []) if isinstance(p, dict) and p.get("name")]
        sq_i = [p["name"] for p in ((match_squads.get(tn_i) or {}).get("players") or []) if isinstance(p, dict) and p.get("name")]
        seen_n: set[str] = set()
        merged_n: list[str] = []
        for nm in st_i + sq_i:
            if nm not in seen_n:
                seen_n.add(nm)
                merged_n.append(nm)
        team_rosters_all[tn_i] = merged_n

    for team_name in (home_team, away_team):
        opp_team = away_team if team_name == home_team else home_team
        st_t = stats_dict[team_name]
        starters = list((custom_lineups.get(team_name) or {}).get("players") or [])
        if not starters:
            continue
        sq_players = (match_squads.get(team_name) or {}).get("players") or []
        espn_meta_by_name = {p["name"]: p.get("_espn") for p in sq_players if isinstance(p, dict) and p.get("_espn")}

        starter_names = [p["name"] for p in starters]
        pos_by_name = {p["name"]: p.get("position", "Center Midfield") for p in starters}
        anchor_by_name = {p["name"]: _anchor_for_pos(p.get("position", ""), idx) for idx, p in enumerate(starters)}

        # Build substitutions FIRST so entered subs are in the active player pool for goals, assists & cards!
        sub_out_list = [p for p in sq_players if isinstance(p, dict) and p.get("started") and p.get("left")]
        sub_in_list = [p for p in sq_players if isinstance(p, dict) and (not p.get("started")) and p.get("entered")]
        sub_in_min_by_player: dict[str, int] = {}
        sub_out_min_by_player: dict[str, int] = {}
        entered_sub_names: list[str] = []

        for i_sub in range(min(len(sub_out_list), len(sub_in_list))):
            p_out = sub_out_list[i_sub]["name"]
            p_in = sub_in_list[i_sub]["name"]
            s_min = min(max_m, max(1, (min(58, max(1, max_m - 12)) + i_sub * 6) if max_m >= 45 else max(1, max_m - 4 + i_sub)))
            ox, oy = anchor_by_name.get(p_out, (55.0, 40.0))
            pos_by_name[p_in] = sub_in_list[i_sub].get("position") or pos_by_name.get(p_out, "Center Midfield")
            anchor_by_name[p_in] = (ox, oy)
            sub_in_min_by_player[p_in] = s_min
            sub_out_min_by_player[p_out] = s_min
            if p_in not in starter_names and p_in not in entered_sub_names:
                entered_sub_names.append(p_in)
            rows.append(_make_event_row(
                match_id, s_min, 0, team_name, p_out, pos_by_name.get(p_out, ""),
                "Substitution", ox, oy,
                substitution_replacement_name=p_in, substitution_outcome_name="Tactical",
            ))

        # Also index any remaining bench names in pos_by_name / anchor_by_name in case ESPN reported a sub goal/card without 'entered' flag
        for bp in sq_players:
            if not isinstance(bp, dict) or not bp.get("name"):
                continue
            bn = bp["name"]
            if bn not in pos_by_name:
                pos_by_name[bn] = bp.get("position") or "Center Midfield"
            if bn not in anchor_by_name:
                anchor_by_name[bn] = _anchor_for_pos(pos_by_name[bn], 6)

        player_names = starter_names + entered_sub_names
        full_squad_names = team_rosters_all.get(team_name) or player_names

        gk_name = next((n for n in starter_names if "goalkeeper" in pos_by_name[n].lower()), starter_names[0])
        outfield = [n for n in player_names if n != gk_name] or player_names
        starter_outfield = [n for n in starter_names if n != gk_name] or starter_names

        # Attackers/midfielders carry higher shot weights
        shot_weights = []
        for n in outfield:
            espn_p = espn_meta_by_name.get(n) or {}
            base_w = 0.7 if any(k in pos_by_name[n] for k in ("Back", "Defender")) else (1.5 if "Midfield" in pos_by_name[n] else 2.6)
            base_w += float(espn_p.get("shots", 0)) * 2.2
            if n in entered_sub_names:
                base_w *= 0.45
            shot_weights.append(max(0.2, base_w))

        def _player_min_window(pn: str) -> tuple[int, int]:
            lo = sub_in_min_by_player.get(pn, 1)
            hi = sub_out_min_by_player.get(pn, max_m)
            lo = max(1, min(lo, max_m))
            hi = max(lo, min(hi, max_m))
            return lo, hi

        # 1. Separate real Shot goals vs Own Goals (never render an Own Goal as a Shot or Assist Pass!)
        t_goals_all = list(goals_by_team[team_name])
        t_og_goals = [g for g in t_goals_all if g.get("is_og")]
        t_reg_goals = [g for g in t_goals_all if not g.get("is_og")]
        n_total_goals = int(st_t.get("goals") or 0)
        n_og = len(t_og_goals)
        n_reg_goals = max(0, n_total_goals - n_og)

        # Emit Own Goal Against events attributed to the defending team (matching StatsBomb & Opta schema!)
        opp_pool = team_rosters_all.get(opp_team) or []
        for og_rec in t_og_goals:
            og_m, _ = _parse_goal_minute(og_rec.get("minute_display") or og_rec.get("minute"))
            og_m = max(1, min(max_m, og_m if og_m > 0 else rng.randint(1, max_m)))
            og_p = _match_player_name(og_rec.get("player", ""), opp_pool) or str(og_rec.get("player") or (opp_pool[1] if len(opp_pool) > 1 else "Cầu thủ"))
            rows.append(_make_event_row(
                match_id, og_m, rng.randint(5, 55), opp_team, og_p, "Center Back",
                "Own Goal Against", rng.uniform(5.0, 14.0), rng.uniform(32.0, 48.0),
            ))

        # 2. Compute exact shot breakdown & exact normalized per-shot xG (0.00 drift vs stats_dict["xg"]!)
        tot_shots = max(n_reg_goals, int(st_t.get("shots") or 0))
        on_tgt = min(tot_shots, max(n_reg_goals, int(st_t.get("shots_on_target") or 0)))
        rem_shots = max(0, tot_shots - n_reg_goals)
        rem_saved = max(0, on_tgt - n_reg_goals)
        blk_shots = min(max(0, rem_shots - rem_saved), max(0, int(st_t.get("blocked_shots") or 0)))
        off_shots = max(0, rem_shots - rem_saved - blk_shots)
        shot_outcomes = (["Saved"] * rem_saved) + (["Blocked"] * blk_shots) + (["Off T"] * off_shots)

        # Keep stats_dict shot counts 100% locked to exact generated shots
        st_t["shots"] = tot_shots
        st_t["shots_on_target"] = on_tgt
        st_t["blocked_shots"] = blk_shots
        st_t["shots_off_target"] = off_shots
        if tot_shots == 0:
            st_t["xg"] = 0.0

        goal_xgs, rem_xgs = _distribute_exact_xg(n_reg_goals, shot_outcomes, float(st_t.get("xg") or 0.0), rng)
        st_t["xg"] = round(sum(goal_xgs) + sum(rem_xgs), 2)

        # Emit regular Shot(Goal) rows + genuine assist passes (matching starters AND entered subs!)
        assist_passes_emitted = 0
        for g_idx in range(n_reg_goals):
            g_rec = t_reg_goals[g_idx] if g_idx < len(t_reg_goals) else {}
            g_min_parsed, _ = _parse_goal_minute(g_rec.get("minute_display") or g_rec.get("minute"))
            g_min = max(1, min(max_m, g_min_parsed if g_min_parsed > 0 else rng.randint(1, max_m)))
            scorer = (
                _match_player_name(g_rec.get("player", ""), player_names)
                or _match_player_name(g_rec.get("player", ""), full_squad_names)
                or rng.choices(outfield, weights=shot_weights, k=1)[0]
            )
            if scorer not in player_names:
                player_names.append(scorer)
            if scorer not in anchor_by_name:
                anchor_by_name[scorer] = _anchor_for_pos(pos_by_name.get(scorer, "Center Forward"), 9)
            # Keep sub-in timestamp consistent if a sub scored earlier than default synthetic sub minute
            if scorer in sub_in_min_by_player and g_min < sub_in_min_by_player[scorer]:
                sub_in_min_by_player[scorer] = max(1, g_min - 2)
            # Align canonical scorer name back onto goals_list so Header and Shotmap show the exact same name
            if g_idx < len(t_reg_goals) and scorer:
                g_rec["player"] = scorer

            s_xg = goal_xgs[g_idx]
            sx = rng.uniform(103.0, 114.5)
            sy = rng.uniform(31.0, 49.0)
            rows.append(_make_event_row(
                match_id, g_min, rng.randint(5, 55), team_name, scorer, pos_by_name.get(scorer, "Center Forward"),
                "Shot", sx, sy,
                shot_outcome_name="Goal", shot_statsbomb_xg=s_xg,
                shot_type_name="Open Play", shot_body_part_name="Right Foot",
            ))

            # Emit assist pass only if there are passes left in team budget & goal wasn't a penalty
            is_pen_goal = bool(g_rec.get("penalty"))
            if not is_pen_goal and int(st_t.get("passes") or 0) > assist_passes_emitted:
                assist_cands = [n for n in outfield if n != scorer] or outfield
                assister = (
                    _match_player_name(g_rec.get("assist", ""), player_names)
                    or _match_player_name(g_rec.get("assist", ""), full_squad_names)
                    or rng.choice(assist_cands)
                )
                if assister == scorer and assist_cands:
                    assister = rng.choice(assist_cands)
                if assister not in anchor_by_name:
                    anchor_by_name[assister] = _anchor_for_pos(pos_by_name.get(assister, "Center Midfield"), 6)
                ax, ay = anchor_by_name[assister]
                ax0 = _clamp(max(ax, sx - rng.uniform(10.0, 26.0)), 30.0, 114.0)
                ay0 = _clamp(ay + rng.uniform(-8.0, 8.0), 6.0, 74.0)
                rows.append(_make_event_row(
                    match_id, g_min, rng.randint(1, 5), team_name, assister, pos_by_name.get(assister, "Center Midfield"),
                    "Pass", ax0, ay0,
                    pass_recipient_name=scorer, pass_end_location_x=round(sx, 2), pass_end_location_y=round(sy, 2),
                    pass_length=round(math.hypot(sx - ax0, sy - ay0), 1),
                    pass_shot_assist=1, pass_goal_assist=1,
                ))
                assist_passes_emitted += 1

        # Emit remaining non-goal shots with exact normalized xG
        for s_out, s_xg in zip(shot_outcomes, rem_xgs):
            shooter = rng.choices(outfield, weights=shot_weights, k=1)[0]
            lo_m, hi_m = _player_min_window(shooter)
            sx = rng.uniform(92.0, 112.0) if s_out == "Saved" else rng.uniform(86.0, 108.0)
            sy = rng.uniform(22.0, 58.0)
            rows.append(_make_event_row(
                match_id, rng.randint(lo_m, hi_m), rng.randint(0, 59), team_name, shooter, pos_by_name.get(shooter, "Center Forward"),
                "Shot", sx, sy,
                shot_outcome_name=s_out, shot_statsbomb_xg=s_xg,
                shot_type_name="Open Play", shot_body_part_name="Right Foot",
            ))

        # 3. Cards (ESPN details matched against starters + subs, exact team card counts)
        y_cards = int(st_t.get("yellow_cards") or 0)
        r_cards = int(st_t.get("red_cards") or 0)
        card_events = [d for d in details_by_team[team_name] if d.get("yellow_card") or d.get("red_card")]
        used_y, used_r = 0, 0
        for cd in card_events:
            c_min, _ = _parse_goal_minute(cd.get("clock"))
            c_min = max(1, min(max_m, c_min if c_min > 0 else rng.randint(1, max_m)))
            c_player = (
                _match_player_name(cd.get("player", ""), player_names)
                or _match_player_name(cd.get("player", ""), full_squad_names)
                or rng.choice(outfield)
            )
            if c_player not in anchor_by_name:
                anchor_by_name[c_player] = _anchor_for_pos(pos_by_name.get(c_player, "Center Midfield"), 5)
            c_name = "Red Card" if cd.get("red_card") else "Yellow Card"
            if cd.get("red_card"):
                used_r += 1
            else:
                used_y += 1
            cx, cy = anchor_by_name[c_player]
            rows.append(_make_event_row(
                match_id, c_min, rng.randint(0, 59), team_name, c_player, pos_by_name.get(c_player, "Center Midfield"),
                "Bad Behaviour", cx, cy, card_name=c_name,
            ))
        for _ in range(max(0, y_cards - used_y)):
            cp = rng.choice(starter_outfield)
            lo_m, hi_m = _player_min_window(cp)
            cx, cy = anchor_by_name[cp]
            rows.append(_make_event_row(match_id, rng.randint(lo_m, hi_m), 10, team_name, cp, pos_by_name.get(cp, ""), "Bad Behaviour", cx, cy, card_name="Yellow Card"))
        for _ in range(max(0, r_cards - used_r)):
            cp = rng.choice(starter_outfield)
            lo_m, hi_m = _player_min_window(cp)
            cx, cy = anchor_by_name[cp]
            rows.append(_make_event_row(match_id, rng.randint(lo_m, hi_m), 10, team_name, cp, pos_by_name.get(cp, ""), "Bad Behaviour", cx, cy, card_name="Red Card"))
        st_t["yellow_cards"] = max(y_cards, used_y)
        st_t["red_cards"] = max(r_cards, used_r)

        # 4. GK saves (exact count matching stats_dict["goalkeeper_saves"])
        n_saves = max(0, int(st_t.get("goalkeeper_saves") or 0))
        for _ in range(n_saves):
            rows.append(_make_event_row(
                match_id, rng.randint(1, max_m), rng.randint(0, 59), team_name, gk_name, "Goalkeeper",
                "Goal Keeper", rng.uniform(3.0, 8.0), rng.uniform(33.0, 47.0),
                gk_type_name="Shot Saved", gk_outcome_name="Saved",
            ))

        # 5. EXACT Tactical Passes (0 drift vs ESPN boxscore / Quick-View / Tab 2 / Tab 5 / Sum of Players!)
        target_tot_passes = max(assist_passes_emitted, int(st_t.get("passes") or 0))
        target_comp_passes = min(target_tot_passes, max(assist_passes_emitted, int(st_t.get("passes_completed") or 0)))
        rem_passes = max(0, target_tot_passes - assist_passes_emitted)
        rem_comp = max(0, target_comp_passes - assist_passes_emitted)
        st_t["passes"] = target_tot_passes
        st_t["passes_completed"] = target_comp_passes

        # Exact key passes (capped at total completed passes so key_passes <= completed_passes always!)
        key_p_target = min(target_comp_passes, max(assist_passes_emitted, int(st_t.get("key_passes") or 0)))
        key_p_left = max(0, key_p_target - assist_passes_emitted)
        st_t["key_passes"] = key_p_target

        # Precompute nearest tactical teammates for cohesive realistic passing network links
        neighbors: dict[str, list[str]] = {}
        for p1 in player_names:
            x1, y1 = anchor_by_name[p1]
            ranked = sorted(
                [p2 for p2 in player_names if p2 != p1],
                key=lambda p2: math.hypot(anchor_by_name[p2][0] - x1, anchor_by_name[p2][1] - y1),
            )
            neighbors[p1] = ranked[:4] if ranked else [p1]

        # Build exact completion boolean array (exact count = rem_comp) and exact key-pass indices
        comp_flags = ([True] * rem_comp) + ([False] * max(0, rem_passes - rem_comp))
        rng.shuffle(comp_flags)

        # Weighted passer selection (starters play full match; subs share proportional passes)
        pass_pool = list(player_names)
        pass_weights = [0.35 if n in entered_sub_names else (0.55 if n == gk_name else 1.0) for n in pass_pool]
        # Pre-assign passers for all rem_passes so we can place key_p_left on EXACT completed outfield passes
        chosen_passers: list[str] = []
        for i_p in range(rem_passes):
            if i_p < len(starter_names) * 2:
                chosen_passers.append(starter_names[i_p % len(starter_names)])
            else:
                chosen_passers.append(rng.choices(pass_pool, weights=pass_weights, k=1)[0])

        comp_outfield_idxs = [i for i in range(rem_passes) if comp_flags[i] and chosen_passers[i] != gk_name]
        if len(comp_outfield_idxs) < key_p_left:
            comp_outfield_idxs = [i for i in range(rem_passes) if comp_flags[i]]
        kp_idx_set = set(rng.sample(comp_outfield_idxs, min(key_p_left, len(comp_outfield_idxs)))) if key_p_left > 0 else set()
        # Keep stats_dict["key_passes"] 100% locked to exact emitted key passes
        st_t["key_passes"] = assist_passes_emitted + len(kp_idx_set)

        for i_p in range(rem_passes):
            passer = chosen_passers[i_p]
            is_ok = comp_flags[i_p]
            rec_cands = neighbors.get(passer) or [p for p in player_names if p != passer] or [passer]
            rec = rng.choice(rec_cands)
            x1, y1 = anchor_by_name[passer]
            x2, y2 = anchor_by_name[rec]
            sx = _clamp(x1 + rng.uniform(-9.0, 9.0), 4.0, 114.0)
            sy = _clamp(y1 + rng.uniform(-8.0, 8.0), 4.0, 76.0)
            ex = _clamp(x2 + rng.uniform(-7.0, 7.0), 5.0, 116.0)
            ey = _clamp(y2 + rng.uniform(-7.0, 7.0), 4.0, 76.0)
            p_len = round(math.hypot(ex - sx, ey - sy), 1)
            lo_m, hi_m = _player_min_window(passer)
            rows.append(_make_event_row(
                match_id, rng.randint(lo_m, hi_m), rng.randint(0, 59), team_name, passer, pos_by_name.get(passer, ""),
                "Pass", sx, sy,
                pass_recipient_name=rec if is_ok else "",
                pass_outcome_name="" if is_ok else "Incomplete",
                pass_end_location_x=round(ex, 2),
                pass_end_location_y=round(ey, 2),
                pass_length=p_len,
                pass_cross=1 if (abs(sy - 40.0) > 22.0 and ex > 94.0 and rng.random() < 0.35) else 0,
                pass_through_ball=1 if (ex - sx > 16.0 and rng.random() < 0.15) else 0,
                pass_switch=1 if abs(ey - sy) >= 32.0 else 0,
                pass_shot_assist=1 if i_p in kp_idx_set else 0,
            ))

        # 6. EXACT Fouls & Defensive/Dribble events (within live clock window!)
        n_fouls = max(0, int(st_t.get("fouls") or 0))
        for _ in range(n_fouls):
            fp = rng.choice(outfield)
            lo_m, hi_m = _player_min_window(fp)
            fx, fy = anchor_by_name[fp]
            rows.append(_make_event_row(
                match_id, rng.randint(lo_m, hi_m), rng.randint(0, 59), team_name, fp, pos_by_name.get(fp, ""),
                "Foul Committed", fx + rng.uniform(-6, 6), fy + rng.uniform(-6, 6),
            ))
        n_def_ev = max(8, int(round(len(outfield) * 3 * (max_m / 90.0))))
        for _ in range(n_def_ev):
            ap = rng.choice(outfield)
            lo_m, hi_m = _player_min_window(ap)
            ax, ay = anchor_by_name[ap]
            etype = rng.choice(("Dribble", "Interception", "Ball Recovery", "Clearance", "Duel"))
            rows.append(_make_event_row(
                match_id, rng.randint(lo_m, hi_m), rng.randint(0, 59), team_name, ap, pos_by_name.get(ap, ""),
                etype, ax + rng.uniform(-11, 11), ay + rng.uniform(-9, 9),
                dribble_outcome_name="Complete" if (etype == "Dribble" and rng.random() < 0.65) else ("Incomplete" if etype == "Dribble" else ""),
            ))

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values(by=["period", "minute", "second"], kind="mergesort").reset_index(drop=True)
    return df_out


def _parse_goal_minute(raw_clock) -> tuple[int, str]:
    s = str(raw_clock or "").replace("′", "").replace("'", "").strip()
    if not s:
        return 0, "?"
    base_s = s.split("+")[0].strip()
    try:
        return int(float(base_s)), s
    except Exception:
        digits = "".join(ch for ch in base_s if ch.isdigit())
        return (int(digits), s) if digits else (0, s)


def _parse_stat_int(h_str: str, fallback: int = 0) -> int:
    try:
        return int(round(float(str(h_str).split("/")[0].replace("%", "").replace(",", "").strip())))
    except Exception:
        return fallback


_MC_BUNDLE_LOCK = threading.Lock()
_MC_BUNDLE_CACHE: "OrderedDict[tuple, tuple[float, tuple]]" = OrderedDict()
_MC_BUNDLE_MAX_ENTRIES = 36

# Gentle single-worker predictive pre-warmer (zero contention on Azure Basic B1 1 vCPU)
_PREWARM_LOCK = threading.Lock()
_PREWARM_QUEUE: list[tuple[dict, str]] = []
_PREWARM_RECENT: dict[str, float] = {}
_PREWARM_THREAD_ALIVE = False
_PREWARM_INDEXES_DONE = False
_PREWARM_LINEUPS_HOOK = None


def register_prewarm_lineups_hook(fn) -> None:
    """Allow app_core to register its fast thread-safe lineup pre-computer for instant 0ms match opens."""
    global _PREWARM_LINEUPS_HOOK
    _PREWARM_LINEUPS_HOOK = fn


def _fixture_prewarm_key(fx: dict) -> str:
    return (
        f"{fx.get('espn_event_id') or fx.get('upcoming_match_id') or fx.get('home_team')}|{fx.get('away_team')}|"
        f"{fx.get('state')}|{fx.get('home_score')}|{fx.get('away_score')}|{str(fx.get('vn_date') or '')[:10]}"
    )


def _prewarm_worker_loop() -> None:
    global _PREWARM_THREAD_ALIVE, _PREWARM_INDEXES_DONE
    try:
        from player_avatar_store import wait_until_server_idle as _wait_idle
    except Exception:
        def _wait_idle(cooldown_s: float = 1.2, max_wait_s: float = 18.0) -> bool:
            _time.sleep(0.5)
            return True

    try:
        # Always yield until the active user click finishes + quiet cooldown passes (0% CPU steal on Azure B1!)
        _time.sleep(0.6)
        while True:
            _wait_idle(cooldown_s=1.35, max_wait_s=20.0)
            job = None
            with _PREWARM_LOCK:
                if not _PREWARM_QUEUE:
                    _PREWARM_THREAD_ALIVE = False
                    return
                job = _PREWARM_QUEUE.pop(0)
            fx, sample_dir = job
            try:
                if not _PREWARM_INDEXES_DONE:
                    _PREWARM_INDEXES_DONE = True
                    _wait_idle(cooldown_s=1.2)
                    _load_latest_club_xi_index(sample_dir)
                    _wait_idle(cooldown_s=1.2)
                    _load_player_position_index(sample_dir)
                    _wait_idle(cooldown_s=1.2)
                    try:
                        import player_avatar_store as _pas
                        _pas._get_ea_fc_index()
                    except Exception:
                        pass
                    _time.sleep(0.15)

                if not fx:
                    continue

                _wait_idle(cooldown_s=1.35)
                res = build_full_match_center_bundle(fx, sample_dir, force_refresh=False, roster_wait_s=None)
                ev_df, st_dict, lu_dict, sq_dict, cm_dict, mo_dict = res
                # Warm starter portraits gently only while server is idle (2-worker cap)
                _wait_idle(cooldown_s=1.35)
                try:
                    import player_avatar_store as _pas
                    ht_w, at_w = cm_dict.get("home_team", ""), cm_dict.get("away_team", "")
                    pairs_w = []
                    for tn_w in (ht_w, at_w):
                        for p_item in ((lu_dict.get(tn_w) or {}).get("players") or [])[:11]:
                            nm = p_item.get("name") if isinstance(p_item, dict) else str(p_item)
                            if nm:
                                pairs_w.append((nm, tn_w))
                    if pairs_w:
                        _pas.prefetch_match_avatars(pairs_w, max_workers=2, max_wait_s=1.0)
                        for pn_w, tn_w in pairs_w:
                            _pas.get_player_avatar_url(pn_w, team_name=tn_w, allow_network=False)
                except Exception:
                    pass
                # Pre-compute lineups & ratings directly into app_core's thread-safe LRU!
                _wait_idle(cooldown_s=1.2)
                hook = _PREWARM_LINEUPS_HOOK
                if callable(hook):
                    try:
                        hook(ev_df, st_dict, lu_dict, cm_dict, mo_dict)
                    except Exception:
                        pass
            except Exception:
                pass
            _time.sleep(0.20)
    finally:
        with _PREWARM_LOCK:
            _PREWARM_THREAD_ALIVE = False


def prewarm_match_center_async(fixtures: list[dict], sample_dir: str, max_items: int = 4) -> None:
    """Quietly pre-warm cold indexes + top visible matches in 1 gentle daemon thread (0ms UI block)."""
    global _PREWARM_THREAD_ALIVE
    now_m = _time.monotonic()
    added = 0
    with _PREWARM_LOCK:
        # Always ensure Phase 0 cold-index warmup runs once even if fixtures list is empty
        if not _PREWARM_INDEXES_DONE and not _PREWARM_QUEUE:
            _PREWARM_QUEUE.append((None, sample_dir))

        # Keep queue short & fresh (prioritize latest visible screen)
        if len(_PREWARM_QUEUE) > max_items:
            _PREWARM_QUEUE[:] = _PREWARM_QUEUE[:max_items]

        for fx in (fixtures or []):
            if added >= max_items:
                break
            if not isinstance(fx, dict):
                continue
            pk = _fixture_prewarm_key(fx)
            ttl_p = 90.0 if str(fx.get("state") or "").lower() == "in" else 900.0
            last_t = _PREWARM_RECENT.get(pk)
            if last_t is not None and (now_m - last_t) < ttl_p:
                continue
            _PREWARM_RECENT[pk] = now_m
            _PREWARM_QUEUE.append((dict(fx), sample_dir))
            added += 1

        # Evict old dedup entries if dict grows
        if len(_PREWARM_RECENT) > 256:
            cutoff = now_m - 1800.0
            for k_old in [k for k, ts in _PREWARM_RECENT.items() if ts < cutoff]:
                _PREWARM_RECENT.pop(k_old, None)

        if _PREWARM_QUEUE and not _PREWARM_THREAD_ALIVE:
            _PREWARM_THREAD_ALIVE = True
            threading.Thread(target=_prewarm_worker_loop, name="MatchCenterPrewarmer", daemon=True).start()


def build_full_match_center_bundle(
    fixture: dict,
    sample_dir: str,
    force_refresh: bool = False,
    roster_wait_s: float | None = 0.25,
):
    """
    Build the complete (events_df, stats_dict, custom_lineups, match_squads, current_match, meta_override)
    tuple expected by app.py Tabs 1–6 for any match from Daily Real-Time Hub (live, upcoming, or finished).
    Memoized per match/state so switching across the 6 Match Center tabs costs <0.1ms.
    """
    ht = str(fixture.get("home_team") or "Home")
    at = str(fixture.get("away_team") or "Away")
    state = str(fixture.get("state") or "pre").lower()
    eid = str(fixture.get("espn_event_id") or "")
    slug = str(fixture.get("espn_slug") or "")
    uid = str(fixture.get("upcoming_match_id") or "")
    vn_d = str(fixture.get("vn_date") or "")[:10]
    vn_t = str(fixture.get("vn_time") or "")
    cache_key = (
        eid or uid or f"{ht}|{at}|{vn_d}",
        state,
        str(fixture.get("home_score")),
        str(fixture.get("away_score")),
        str(fixture.get("status_detail") or ""),
        sample_dir,
    )
    ttl_sec = 60.0 if state == "in" else 1800.0
    now_m = _time.monotonic()
    if not force_refresh:
        with _MC_BUNDLE_LOCK:
            hit = _MC_BUNDLE_CACHE.get(cache_key)
            if hit is not None and (now_m - hit[0]) <= ttl_sec:
                _MC_BUNDLE_CACHE.move_to_end(cache_key)
                ev_c, st_c, lu_c, sq_c, cm_c, mo_c = hit[1]
                return ev_c, st_c, lu_c, sq_c, dict(cm_c), dict(mo_c)

    res = _build_full_match_center_bundle_uncached(
        fixture, sample_dir, force_refresh=force_refresh, roster_wait_s=roster_wait_s, cache_key_hint=cache_key
    )
    with _MC_BUNDLE_LOCK:
        _MC_BUNDLE_CACHE[cache_key] = (_time.monotonic(), res)
        _MC_BUNDLE_CACHE.move_to_end(cache_key)
        while len(_MC_BUNDLE_CACHE) > _MC_BUNDLE_MAX_ENTRIES:
            _MC_BUNDLE_CACHE.popitem(last=False)
    ev_r, st_r, lu_r, sq_r, cm_r, mo_r = res
    return ev_r, st_r, lu_r, sq_r, dict(cm_r), dict(mo_r)


def _build_full_match_center_bundle_uncached(
    fixture: dict,
    sample_dir: str,
    force_refresh: bool = False,
    roster_wait_s: float | None = 0.25,
    cache_key_hint: tuple | None = None,
):
    from daily_realtime_hub import get_espn_match_summary

    ht = str(fixture.get("home_team") or "Home")
    at = str(fixture.get("away_team") or "Away")
    state = str(fixture.get("state") or "pre").lower()
    eid = str(fixture.get("espn_event_id") or "")
    slug = str(fixture.get("espn_slug") or "")
    uid = str(fixture.get("upcoming_match_id") or "")
    vn_d = str(fixture.get("vn_date") or "")[:10]
    vn_t = str(fixture.get("vn_time") or "")
    comp_lbl = str(fixture.get("competition") or "NCKH TUD65 Match Center")
    _xi_cache_box: list = [None]

    def _get_xi_index():
        if _xi_cache_box[0] is None:
            _xi_cache_box[0] = _load_latest_club_xi_index(sample_dir)
        return _xi_cache_box[0]

    ai_summary = None
    if fixture.get("prob_H") is not None:
        ai_summary = {
            "prob_H": fixture.get("prob_H"),
            "prob_D": fixture.get("prob_D"),
            "prob_A": fixture.get("prob_A"),
            "pred_home_goals": fixture.get("pred_home_goals"),
            "pred_away_goals": fixture.get("pred_away_goals"),
            "odds": fixture.get("odds") or {},
            "upcoming_match_id": uid,
        }

    # --- CASE A: LIVE ('in') or ESPN FINISHED ('post') ---
    if state in ("in", "post") and eid and slug:
        summ = get_espn_match_summary(slug, eid, force_refresh=force_refresh, fallback_match=fixture)
        s_state = summ.get("state") or state
        h_info = summ.get("home") or {}
        a_info = summ.get("away") or {}
        ht = str(h_info.get("name") or ht)
        at = str(a_info.get("name") or at)
        hs = int(h_info["score"]) if h_info.get("score") is not None else int(fixture.get("home_score") or 0)
        as_ = int(a_info["score"]) if a_info.get("score") is not None else int(fixture.get("away_score") or 0)

        rosters = summ.get("rosters") or []
        h_ros = rosters[0] if len(rosters) >= 1 else None
        a_ros = rosters[1] if len(rosters) >= 2 else None
        need_xi = not (
            h_ros and len(h_ros.get("starters") or []) >= 11
            and a_ros and len(a_ros.get("starters") or []) >= 11
        )
        xi_use = _get_xi_index() if need_xi else {}

        # Parallel-fetch ESPN team rosters (cached 24h) ONLY for teams with any bench player missing local position
        def _needs_espn_roster_pos(ros_obj, t_nm):
            if not ros_obj or not ros_obj.get("team_id"):
                return False
            for bp in (ros_obj.get("bench") or []):
                bnm = str(bp.get("name") or bp.get("short_name") or "").strip()
                if bnm and not (_map_espn_pos_to_sb(bp.get("pos", "")) or lookup_player_position_sb(bnm, t_nm, sample_dir)):
                    return True
            return False

        h_pos_map, a_pos_map = {}, {}
        fetch_jobs = []
        if _needs_espn_roster_pos(h_ros, ht):
            fetch_jobs.append(("h", str(h_ros.get("team_id") or "")))
        if _needs_espn_roster_pos(a_ros, at):
            fetch_jobs.append(("a", str(a_ros.get("team_id") or "")))
        if fetch_jobs:
            # First check instant RAM cache; only hit HTTP for uncached team rosters
            uncached_jobs = []
            now_rm = _time.monotonic()
            with _ESPN_ROSTER_POS_LOCK:
                for side_k, tid_k in fetch_jobs:
                    hit_r = _ESPN_ROSTER_POS_CACHE.get((slug, tid_k))
                    if hit_r is not None and (now_rm - hit_r[0]) <= _ESPN_ROSTER_POS_TTL:
                        if side_k == "h":
                            h_pos_map = hit_r[1]
                        else:
                            a_pos_map = hit_r[1]
                    else:
                        uncached_jobs.append((side_k, tid_k))

            if uncached_jobs:
                if roster_wait_s is None:
                    # Background pre-warmer mode: wait cleanly so 100% of bench positions are cached before user clicks
                    with ThreadPoolExecutor(max_workers=len(uncached_jobs)) as pool:
                        futs = {pool.submit(fetch_espn_team_roster_positions, slug, tid_k): side_k for side_k, tid_k in uncached_jobs}
                        for fut, side_k in futs.items():
                            try:
                                res_m = fut.result()
                                if side_k == "h":
                                    h_pos_map = res_m
                                else:
                                    a_pos_map = res_m
                            except Exception:
                                pass
                else:
                    # Interactive click fast-path: wait at most roster_wait_s (e.g. 0.25s); stragglers finish in background
                    from concurrent.futures import wait as _cf_wait
                    pool = ThreadPoolExecutor(max_workers=len(uncached_jobs))
                    futs = {pool.submit(fetch_espn_team_roster_positions, slug, tid_k): side_k for side_k, tid_k in uncached_jobs}
                    done, not_done = _cf_wait(list(futs.keys()), timeout=max(0.05, float(roster_wait_s)))
                    for fut in done:
                        side_k = futs[fut]
                        try:
                            res_m = fut.result()
                            if side_k == "h":
                                h_pos_map = res_m
                            else:
                                a_pos_map = res_m
                        except Exception:
                            pass
                    if not_done:
                        def _finish_rosters_bg(_nd=not_done, _pl=pool, _ck=cache_key_hint):
                            try:
                                _cf_wait(list(_nd), timeout=2.0)
                                # Evict partial bundle so next open picks up newly cached ESPN roster positions
                                if _ck is not None:
                                    with _MC_BUNDLE_LOCK:
                                        _MC_BUNDLE_CACHE.pop(_ck, None)
                            finally:
                                _pl.shutdown(wait=False)
                        threading.Thread(target=_finish_rosters_bg, name="ESPNRosterDrainBG", daemon=True).start()
                    else:
                        pool.shutdown(wait=False)

        h_lu, h_sq = _roster_to_lineup_and_squad(h_ros, ht, xi_use, sample_dir=sample_dir, espn_pos_map=h_pos_map)
        a_lu, a_sq = _roster_to_lineup_and_squad(a_ros, at, xi_use, sample_dir=sample_dir, espn_pos_map=a_pos_map)
        custom_lineups = {ht: h_lu, at: a_lu}
        match_squads = {ht: h_sq, at: a_sq}

        stat_map = {k: (h_s, a_s, h_n, a_n) for k, _lbl, h_s, a_s, h_n, a_n in (summ.get("stats") or [])}

        # Parse goals & details FIRST so Own Goals and live minute are known before computing team boxscore stats!
        goals_list = []
        details_norm = []
        h_id, a_id = str(h_info.get("id") or ""), str(a_info.get("id") or "")
        for d in (summ.get("details") or []):
            is_h = (h_id and str(d.get("team_id") or "") == h_id) or (not d.get("team_id") and d.get("team_name") == ht)
            t_label = ht if is_h else at
            d_copy = dict(d)
            d_copy["team_name"] = t_label
            details_norm.append(d_copy)
            if d.get("scoring_play"):
                g_min_int, g_min_disp = _parse_goal_minute(d.get("clock"))
                goals_list.append({
                    "player": str(d.get("player") or "Cầu thủ"),
                    "assist": str(d.get("assist") or ""),
                    "minute": g_min_int,
                    "minute_display": g_min_disp,
                    "team": t_label,
                    "is_og": bool(d.get("own_goal")),
                    "penalty": bool(d.get("penalty")),
                })

        h_og_cnt = sum(1 for g in goals_list if g.get("team") == ht and g.get("is_og"))
        a_og_cnt = sum(1 for g in goals_list if g.get("team") == at and g.get("is_og"))
        st_det = str(summ.get("status_detail") or fixture.get("status_detail") or ("LIVE" if s_state == "in" else "FT"))
        live_min = _parse_live_clock_minute(st_det, s_state, summ.get("key_events") or [])

        def _team_bs(is_h: bool, goals_cnt: int, og_cnt: int) -> dict:
            idx_s = 0 if is_h else 1
            num_idx = 2 if is_h else 3
            non_og = max(0, goals_cnt - og_cnt)
            poss = float(stat_map["possessionPct"][num_idx]) if "possessionPct" in stat_map else 50.0
            shots = (
                max(non_og, int(round(stat_map["totalShots"][num_idx])))
                if "totalShots" in stat_map
                else max(non_og + (2 if s_state == "post" else 0), 5 if s_state == "post" else non_og)
            )
            on_tgt = (
                int(round(stat_map["shotsOnTarget"][num_idx]))
                if "shotsOnTarget" in stat_map
                else max(non_og, int(round(shots * 0.36)))
            )
            on_tgt = min(shots, max(non_og, on_tgt))
            rem_s = max(0, shots - on_tgt)
            blk = rem_s // 3
            off_tgt = max(0, rem_s - blk)
            if "accuratePasses" in stat_map:
                raw_str = stat_map["accuratePasses"][idx_s]
                p_comp = max(0, int(round(stat_map["accuratePasses"][num_idx])))
                p_tot = _parse_stat_int(raw_str.split("/")[1].split()[0], p_comp) if "/" in raw_str else max(p_comp, int(round(p_comp / 0.82)))
                p_tot = max(p_comp, p_tot)
            else:
                scale_m = max(0.12, min(1.0, live_min / 90.0))
                p_tot = max(12, int(round((120 + poss * 3.5) * scale_m)))
                p_comp = int(round(p_tot * 0.80))
            saves = int(round(stat_map["saves"][num_idx])) if "saves" in stat_map else None
            corners = int(round(stat_map["wonCorners"][num_idx])) if "wonCorners" in stat_map else max(0, shots // 3)
            fouls = int(round(stat_map["foulsCommitted"][num_idx])) if "foulsCommitted" in stat_map else max(1, int(round(8 * live_min / 90.0)))
            yc = int(round(stat_map["yellowCards"][num_idx])) if "yellowCards" in stat_map else 0
            rc = int(round(stat_map["redCards"][num_idx])) if "redCards" in stat_map else 0
            xg = round(non_og * 0.36 + on_tgt * 0.14 + max(0, shots - on_tgt) * 0.045, 2) if shots > 0 else 0.0
            kp_est = min(max(0, p_comp), max(non_og, int(round(shots * 0.65)))) if shots > 0 else 0
            return {
                "possession_seconds": round(poss * 30.0, 1),
                "possession_pct": round(poss, 1),
                "shots": shots,
                "shots_on_target": on_tgt,
                "shots_off_target": off_tgt,
                "blocked_shots": blk,
                "xg": xg,
                "key_passes": kp_est,
                "goalkeeper_saves": saves,
                "corners": corners,
                "fouls": fouls,
                "free_kicks": max(0, fouls + (1 if fouls > 0 else 0)),
                "yellow_cards": yc,
                "red_cards": rc,
                "goals": goals_cnt,
                "passes": max(1, p_tot),
                "passes_completed": min(p_comp, max(1, p_tot)),
            }

        h_bs = _team_bs(True, hs, h_og_cnt)
        a_bs = _team_bs(False, as_, a_og_cnt)
        # Ensure possession sums strictly to 100.0% and missing saves match opp_on_target - opp_non_og_goals
        h_bs["possession_pct"] = round(h_bs["possession_pct"], 1)
        a_bs["possession_pct"] = round(100.0 - h_bs["possession_pct"], 1)
        if h_bs["goalkeeper_saves"] is None:
            h_bs["goalkeeper_saves"] = max(0, a_bs["shots_on_target"] - max(0, as_ - a_og_cnt))
        if a_bs["goalkeeper_saves"] is None:
            a_bs["goalkeeper_saves"] = max(0, h_bs["shots_on_target"] - max(0, hs - h_og_cnt))
        stats_dict = {ht: h_bs, at: a_bs}

        mid_str = f"daily_espn_{eid}"
        seed_s = f"{eid}:{hs}:{as_}:{stats_dict[ht]['shots']}:{stats_dict[at]['shots']}"
        events_df = _synthesize_match_events(
            mid_str, ht, at, custom_lineups, match_squads, stats_dict, goals_list, details_norm, seed_s,
            max_minute=live_min,
        )

        gi = summ.get("game_info") or {}
        bcasts = gi.get("broadcasts") or []
        officials = gi.get("officials") or []
        current_match = {
            "id": mid_str,
            "stage": "Trực tiếp ESPN" if s_state == "in" else "ESPN Match Summary",
            "home_team": ht,
            "away_team": at,
            "home_logo": str(h_info.get("logo") or fixture.get("home_logo") or ""),
            "away_logo": str(a_info.get("logo") or fixture.get("away_logo") or ""),
            "home_score": hs,
            "away_score": as_,
            "pen_home": None,
            "pen_away": None,
            "stadium": gi.get("venue") or fixture.get("venue") or "Sân vận động giải đấu",
            "referee": ", ".join(officials[:2]) if officials else "Trọng tài FIFA / Liên đoàn",
            "goals": goals_list,
            "live_state": s_state,
            "live_minute": live_min,
            "live_status_badge": f"🔴 TRỰC TIẾP · {st_det}" if s_state == "in" else f"HẾT GIỜ · {st_det}",
            "is_upcoming_preview": False,
            "fetched_vn": summ.get("fetched_vn") or "",
            "espn_key_events": summ.get("key_events") or [],
            "espn_commentary": summ.get("commentary") or [],
            "espn_broadcasts": bcasts,
            "espn_videos": summ.get("videos") or [],
            "prematch_ai_summary": ai_summary,
        }
        meta_override = {
            "id": mid_str,
            "competition": comp_lbl,
            "date": vn_d,
            "stage": current_match["stage"],
            "source_type": f"daily_live_{summ.get('fetched_vn', st_det)}",
            "is_upcoming": False,
            "upcoming_match_id": uid,
            "home_team": ht,
            "away_team": at,
            "home_logo": str(h_info.get("logo") or fixture.get("home_logo") or ""),
            "away_logo": str(a_info.get("logo") or fixture.get("away_logo") or ""),
            "home_score": hs,
            "away_score": as_,
        }
        return events_df, stats_dict, custom_lineups, match_squads, current_match, meta_override

    # --- CASE B & C: UPCOMING ('pre') or HISTORICAL ('post' without ESPN ID) ---
    is_pre = (state == "pre")
    h_ros_pre, a_ros_pre = None, None
    if is_pre and eid and slug:
        kts = float(fixture.get("kickoff_ts") or 0.0)
        now_ts = datetime.now(timezone.utc).timestamp()
        if kts > 0 and abs(kts - now_ts) <= 7200:
            summ_pre = get_espn_match_summary(slug, eid, force_refresh=False, fallback_match=fixture)
            rs_pre = summ_pre.get("rosters") or []
            if len(rs_pre) >= 2:
                h_ros_pre, a_ros_pre = rs_pre[0], rs_pre[1]

    xi_index_pre = _get_xi_index()
    h_lu, h_sq = _roster_to_lineup_and_squad(h_ros_pre, ht, xi_index_pre, sample_dir=sample_dir)
    a_lu, a_sq = _roster_to_lineup_and_squad(a_ros_pre, at, xi_index_pre, sample_dir=sample_dir)
    custom_lineups = {ht: h_lu, at: a_lu}
    match_squads = {ht: h_sq, at: a_sq}

    ph = _safe_float(fixture.get("prob_H"), 38.0)
    pa = _safe_float(fixture.get("prob_A"), 34.0)
    h_poss = round(_clamp(50.0 + (ph - pa) * 0.20, 36.0, 64.0), 1)
    a_poss = round(100.0 - h_poss, 1)

    if is_pre:
        hs, as_ = 0, 0
        h_xg = round(_safe_float(fixture.get("pred_home_goals"), 1.38), 2)
        a_xg = round(_safe_float(fixture.get("pred_away_goals"), 1.15), 2)
    else:
        hs = int(round(_safe_float(fixture.get("home_score"), 0)))
        as_ = int(round(_safe_float(fixture.get("away_score"), 0)))
        h_xg = round(_safe_float(fixture.get("hist_home_xg"), max(0.35, hs * 0.85 + 0.35)), 2)
        a_xg = round(_safe_float(fixture.get("hist_away_xg"), max(0.35, as_ * 0.85 + 0.35)), 2)

    def _proj_stats(team_xg: float, poss: float, goals_cnt: int) -> dict:
        shots = int(round(max(goals_cnt + 4, 7 + team_xg * 4.4)))
        on_tgt = min(shots, int(round(max(goals_cnt, shots * 0.36))))
        blk = min(max(0, shots - on_tgt), max(1, shots // 4))
        off_tgt = max(0, shots - on_tgt - blk)
        p_tot = int(round(250 + poss * 5.4))
        acc_rate = _clamp(0.76 + (poss - 40.0) * 0.0022, 0.74, 0.88)
        p_comp = int(round(p_tot * acc_rate))
        return {
            "possession_seconds": round(poss * 30.0, 1),
            "possession_pct": poss,
            "shots": shots,
            "shots_on_target": on_tgt,
            "shots_off_target": off_tgt,
            "blocked_shots": blk,
            "xg": team_xg,
            "key_passes": min(p_comp, max(goals_cnt + 3, int(round(shots * 0.65)))),
            "goalkeeper_saves": 0,
            "corners": int(round(max(2, shots * 0.38))),
            "fouls": 11 if poss < 50 else 10,
            "free_kicks": 12,
            "yellow_cards": 2,
            "red_cards": 0,
            "goals": goals_cnt,
            "passes": p_tot,
            "passes_completed": p_comp,
        }

    h_proj = _proj_stats(h_xg, h_poss, hs)
    a_proj = _proj_stats(a_xg, a_poss, as_)
    # Exact physics: GK saves == opponent shots on target minus opponent goals scored!
    h_proj["goalkeeper_saves"] = max(0, a_proj["shots_on_target"] - (0 if is_pre else as_))
    a_proj["goalkeeper_saves"] = max(0, h_proj["shots_on_target"] - (0 if is_pre else hs))
    stats_dict = {ht: h_proj, at: a_proj}

    seed_prefix = f"{'pre' if is_pre else 'post'}:{ht}:{at}:{vn_d}"
    h_hash = hashlib.md5(seed_prefix.encode("utf-8")).hexdigest()[:10]
    mid_str = f"daily_{'pre' if is_pre else 'hist'}_{uid or eid or h_hash}"
    goals_list = []
    if not is_pre:
        rng_g = random.Random(int(h_hash, 16))
        for g_team, g_cnt, lu_dict in ((ht, hs, h_lu), (at, as_, a_lu)):
            out_names = [p["name"] for p in lu_dict["players"][1:]] or [p["name"] for p in lu_dict["players"]]
            for _ in range(g_cnt):
                goals_list.append({
                    "player": rng_g.choice(out_names),
                    "assist": "",
                    "minute": int(rng_g.randint(6, 89)),
                    "team": g_team,
                    "is_og": False,
                })

    events_df = _synthesize_match_events(
        mid_str, ht, at, custom_lineups, match_squads, stats_dict, goals_list, [], seed_prefix
    )

    date_disp = f"{vn_d[8:10]}/{vn_d[5:7]}/{vn_d[:4]}" if len(vn_d) == 10 else vn_d
    kickoff_disp = f"{vn_t} · {date_disp}" if (vn_t and date_disp) else (vn_t or date_disp)
    current_match = {
        "id": mid_str,
        "stage": "Dự kiến & Phân tích trước trận" if is_pre else "Kết quả & Thống kê 2026/27",
        "home_team": ht,
        "away_team": at,
        "home_logo": str(fixture.get("home_logo") or ""),
        "away_logo": str(fixture.get("away_logo") or ""),
        "home_score": hs,
        "away_score": as_,
        "pen_home": None,
        "pen_away": None,
        "stadium": fixture.get("venue") or f"Sân nhà {ht}",
        "referee": "FIFA / Liên đoàn Bóng đá",
        "goals": goals_list,
        "live_state": "pre" if is_pre else "post",
        "live_status_badge": (f"⏰ SẮP DIỄN RA · {vn_t}" if vn_t else "⏰ SẮP DIỄN RA") if is_pre else "HẾT GIỜ · FT",
        "is_upcoming_preview": is_pre,
        "kickoff_disp": kickoff_disp,
        "prematch_ai_summary": ai_summary,
    }
    meta_override = {
        "id": mid_str,
        "competition": comp_lbl,
        "date": vn_d,
        "stage": current_match["stage"],
        "source_type": "daily_pre_ai" if is_pre else "daily_hist_26",
        "is_upcoming": is_pre,
        "upcoming_match_id": uid,
        "home_team": ht,
        "away_team": at,
        "home_logo": str(fixture.get("home_logo") or ""),
        "away_logo": str(fixture.get("away_logo") or ""),
        "home_score": hs,
        "away_score": as_,
    }
    return events_df, stats_dict, custom_lineups, match_squads, current_match, meta_override
