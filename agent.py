#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Space Reels Agent v7 (free-tier stack: Gemini free tier, edge-tts, NASA / Pixabay / Pexels, FFmpeg)

Pipeline (one 720p 60fps Reel/Short per run)
  1. Live signals      : Instagram Reels top_media + YouTube trending/viral space videos & pure-astronomy
                         creator RSS + NASA/ESA/Space.com/UniverseToday/Phys.org/Sky&Telescope RSS + HN.
                         Pre-filtered against history.json before calling Gemini (zero wasted quota).
  2. Topic + storyboard: Gemini picks a fresh, high-curiosity astronomy topic and writes a Gen-Z Hinglish
                         storyboard with anti-cliche hooks & strict visual-to-speech alignment. Confirms
                         uniqueness & astronomy validity immediately (up to 4 retries with explicit
                         exclusion feedback; zero hardcoded offline fallback pack).
  3. Voice & Lip-Sync  : Per-scene Edge TTS (en-AU-WilliamMultilingualNeural) with resilient retries +
                         sample-exact concat + RMS amplitude envelope (~83ms @ 60fps) driving the host
                         avatar mouth strictly closed & still on every pause.
  4. Real visuals      : Parallel NASA / Pixabay / Pexels (video + photo) matching with scene-unique
                         keyword scoring so each clip closely matches what is spoken in that second.
  5. Studio 60fps Edit : 720x1280 @ 60fps H.264 High@L4.2, smooth xfade transitions, color grade, top
                         retention progress bar, audio-driven top-right PiP host (faceOpenNobg/faceClosedNobg),
                         brief fullscreen observatory host finale (faceOpen/faceClosed), kinetic gold-highlight
                         captions, loudnorm + ducked music + subtle synthesized transition SFX.
  6. Publish & Memory  : Instagram Graph API + YouTube Shorts upload; compact schema-v4 history.json update.

Self-test (offline, never publishes): python agent.py --self-test
"""
import os
import re
import sys
import json
import math
import time
import wave
import array
import asyncio
import base64
import shutil
import hashlib
import subprocess
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import xml.etree.ElementTree as ET

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:  # pragma: no cover
    requests = None
    HTTPAdapter = None
    Retry = None

# ==========================================================================================
# 1. CONFIGURATION & SECRETS
# ==========================================================================================
SCHEME = "https://"


def host(*parts):
    """Join hostnames dynamically so editors never convert them into Markdown links."""
    return SCHEME + ".".join(parts)


URL_AI_STUDIO = host("generativelanguage", "googleapis", "com")
URL_NASA_API = host("images-api", "nasa", "gov")
URL_PIXABAY = host("pixabay", "com")
URL_PEXELS = host("api", "pexels", "com")
URL_HN = host("hn", "algolia", "com")
URL_LITTERBOX = host("litterbox", "catbox", "moe")
URL_0X0 = host("0x0", "st")
URL_TMPFILES = host("tmpfiles", "org")
URL_GOOGLE_OAUTH = host("oauth2", "googleapis", "com")
URL_GOOGLE_API = host("www", "googleapis", "com")
URL_YOUTUBE = host("www", "youtube", "com")


def env_clean(name, default=""):
    return os.getenv(name, default).strip().strip('"').strip("'")


def env_list(name):
    raw = os.getenv(name, "").replace("\n", ",")
    return [k.strip().strip('"').strip("'") for k in raw.split(",") if k.strip()]


def env_bool(name, default):
    raw = env_clean(name, "true" if default else "false").lower()
    return raw in ("1", "true", "yes", "on")


def env_float(name, default, lo, hi):
    try:
        v = float(env_clean(name, str(default)))
    except ValueError:
        v = default
    return max(lo, min(hi, v))


GEMINI_KEYS = env_list("GEMINI_API_KEYS")
PIXABAY_KEYS = env_list("PIXABAY_API_KEYS")
PEXELS_KEYS = env_list("PEXELS_API_KEYS")

IG_USER_ID = env_clean("IG_USER_ID")
IG_ACCESS_TOKEN = env_clean("IG_ACCESS_TOKEN")
IG_API_VERSION = env_clean("IG_API_VERSION", "v24.0") or "v24.0"
IG_GRAPH_HOST = env_clean("IG_GRAPH_HOST", "graph.facebook.com") or "graph.facebook.com"
AUTO_PUBLISH_IG = env_bool("AUTO_PUBLISH_IG", True)

# ---- YouTube Shorts (YouTube Data API v3) ----
AUTO_PUBLISH_YT = env_bool("AUTO_PUBLISH_YT", True)
YT_PRIVACY = env_clean("YT_PRIVACY", "public").lower() or "public"
YT_TOKEN_JSON = env_clean("YT_TOKEN_JSON")
YT_CLIENT_SECRETS_JSON = env_clean("YT_CLIENT_SECRETS_JSON")

HISTORY_FILE = env_clean("HISTORY_FILE", "history.json") or "history.json"
HISTORY_RECORD_DRY_RUN = env_bool("HISTORY_RECORD_DRY_RUN", False)

# ---- Voice (Edge TTS, free). Default locked to the preferred multilingual voice ----
DEFAULT_VOICE = "en-AU-WilliamMultilingualNeural"
VOICE = env_clean("TTS_VOICE", DEFAULT_VOICE) or DEFAULT_VOICE
VOICE_FALLBACKS = env_list("TTS_VOICE_FALLBACKS") or [
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "hi-IN-MadhurNeural",
]
_rate = env_clean("TTS_RATE", "+4%")
TTS_RATE = _rate if re.fullmatch(r"[+-]\d{1,2}%", _rate) else "+4%"
_pitch = env_clean("TTS_PITCH", "-2Hz")
TTS_PITCH = _pitch if re.fullmatch(r"[+-]\d{1,2}Hz", _pitch) else "-2Hz"

# ---- Gemini (free tier only, bounded failover across keys & models) ----
GEMINI_MODELS = env_list("GEMINI_MODELS") or [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
]
MAX_GEMINI_ATTEMPTS = 10  # hard ceiling on total Gemini HTTP calls per run (supports uniqueness retries)
MAX_TOPIC_RETRIES = 4     # explicit duplicate/quality retries before failing fast

# ---- Video format (9:16 Shorts/Reels, 1080p 60fps with 720p 60fps upload fallback) ----
W, H, FPS = 1080, 1920, 60
FIT_FG_W = 2040
TRANSITION_FRAMES = 9  # 0.15s @ 60fps smooth xfade transitions
try:
    NUM_SCENES = max(6, min(12, int(env_clean("REEL_SCENES", "8") or "8")))
except ValueError:
    NUM_SCENES = 8
_img_raw = env_clean("IMAGE_SCENES", "2,5") or "2,5"
IMAGE_SCENES = {int(x) for x in _img_raw.split(",") if x.strip().isdigit()}
_dropped = sorted(i for i in IMAGE_SCENES if i >= NUM_SCENES)
IMAGE_SCENES = {i for i in IMAGE_SCENES if i < NUM_SCENES}

# ---- Host Avatar Overlay (audio-RMS driven lip-sync; mouth-only motion) ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HOST_CLOSED_NOBG = env_clean("HOST_CLOSED_NOBG", "faceClosedNobg.png") or "faceClosedNobg.png"
HOST_OPEN_NOBG = env_clean("HOST_OPEN_NOBG", "faceOpenNobg.png") or "faceOpenNobg.png"
HOST_CLOSED_BG = env_clean("HOST_CLOSED_BG", "faceClosed.png") or "faceClosed.png"
HOST_OPEN_BG = env_clean("HOST_OPEN_BG", "faceOpen.png") or "faceOpen.png"
ENABLE_HOST_AVATAR = env_bool("ENABLE_HOST_AVATAR", True)
ENABLE_HOST_FINALE = env_bool("ENABLE_HOST_FINALE", True)
HOST_PIP_SIZE = 316
HOST_PIP_X = W - HOST_PIP_SIZE - 36
HOST_PIP_Y = 176
CHANNEL_HANDLE = env_clean("CHANNEL_HANDLE", "@aether.origin") or "@aether.origin"

# ---- Audio / timing ----
SR = 48000
SCENE_GAP = env_float("SCENE_GAP_SECONDS", 0.16, 0.08, 0.30)
TAIL_SECONDS = 0.40
AUDIO_TAIL_PAD = 0.25
SEG_SILENCE_DB = -45
MAX_INTERNAL_SILENCE = 0.65
FINAL_MUTE_DB, FINAL_MUTE_MAX = -50, 0.80
FINAL_QUIET_DB, FINAL_QUIET_MAX = -38, 1.20
SCENE_LEVEL_SPREAD_DB = 12.0
MIN_REEL_SECONDS = 20.0
MAX_REEL_SECONDS = 40.0
MUSIC_VOLUME = env_float("MUSIC_VOLUME", 0.12, 0.0, 0.4)
MAX_VIDEO_MB = 60
MAX_IMAGE_MB = 20
KEEP_TEMP = env_bool("KEEP_TEMP", False)

TEMP_DIR = "temp_clips"
FINAL_VIDEO = "final_reel.mp4"
FINAL_VIDEO_720 = "final_reel_720p.mp4"
PARTIAL_VIDEO = "final_reel.partial.mp4"
MANIFEST_FILE = "run_manifest.json"
SUMMARY_FILE = "run_summary.json"
STORYBOARD_FILE = "storyboard.json"

LOCKED_COMBO = None
FAILED_COMBOS = set()
DEAD_MODELS = set()
_MODELS_DISCOVERED = False
GEMINI_EXHAUSTED = False
_YT_OAUTH_BLOCKED = False
_YT_KEY_BLOCKED = False

SECRET_VALUES = [s for s in (GEMINI_KEYS + PIXABAY_KEYS + PEXELS_KEYS + [IG_ACCESS_TOKEN]) if s and len(s) > 6]
WARNINGS = []

TTS_ENGINE = None
PUBLISH_BLOCKED = False


def log(msg):
    print(redact(msg), flush=True)


def warn(msg):
    WARNINGS.append(redact(msg))
    log(f"[WARN] {msg}")


def redact(text):
    text = str(text)
    for s in SECRET_VALUES:
        text = text.replace(s, "***")
    text = re.sub(r"(access_token=|key=|[?&]key=)[A-Za-z0-9_\-.]{8,}", r"\1***", text)
    return text


def clean_url(raw_url):
    cleaned = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", str(raw_url).strip())
    return cleaned.replace("https://https://", "https://")


def make_session():
    if requests is None:
        return None
    s = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        respect_retry_after_header=True,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "Mozilla/5.0 (compatible; SpaceReelsAgent/6.0)"})
    return s


HTTP = make_session()


def http_get(url, **kw):
    kw.setdefault("timeout", 15)
    return HTTP.get(url, **kw)


def day_seed():
    return int(datetime.now(timezone.utc).strftime("%Y%m%d"))


def rotated(lst, seed=None):
    """Deterministic rotation across keys/files."""
    if not lst:
        return []
    k = (day_seed() if seed is None else seed) % len(lst)
    return list(lst[k:]) + list(lst[:k])


def atomic_write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def safe_json(obj):
    return json.loads(redact(json.dumps(obj, ensure_ascii=False, default=str)))


# ==========================================================================================
# 2. MEMORY (history.json, lean schema v4) & SEMANTIC DE-DUPLICATION
# ==========================================================================================
HISTORY_SCHEMA_VERSION = 4
_LEGACY_LIST_KEYS = ("topics", "core_subjects", "media_ids", "archetypes", "posts")


def _empty_history():
    return {
        "schema_version": HISTORY_SCHEMA_VERSION,
        "entries": [],
        "media_ids": [],
    }


def load_history(path=None):
    path = path or HISTORY_FILE
    base = _empty_history()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if raw:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as e:
                backup = f"{path}.corrupt-{int(time.time())}"
                shutil.copyfile(path, backup)
                raise RuntimeError(
                    f"{path} is not valid JSON ({e}). A copy was saved to {backup}. "
                    "Fix or restore it; the agent refuses to overwrite history."
                )
            if isinstance(data, list):
                data = {"topics": [str(x) for x in data]}
            if isinstance(data, dict):
                for k, v in data.items():
                    base[k] = v
                for k in _LEGACY_LIST_KEYS + ("entries",):
                    if k in base and not isinstance(base.get(k), list):
                        base[k] = []
    migrate_history(base)
    return base


def _compact_entry(raw):
    title = str(raw.get("title") or raw.get("topic_title") or raw.get("topic") or "").strip()
    slug = str(raw.get("slug") or raw.get("core_subject_slug") or "").strip()
    subj = str(raw.get("subject") or raw.get("canonical_subject") or "").strip()
    if not subj:
        subj = primary_entity(f"{slug} {title}") or norm_subject(slug or title)
    phen = str(raw.get("phenomenon") or raw.get("angle") or "").strip()[:160]
    arch = str(raw.get("archetype") or "").strip()[:80]
    out = {"title": title, "slug": slug, "subject": subj, "phenomenon": phen}
    if arch:
        out["archetype"] = arch
    ig_id = raw.get("ig_id") or raw.get("ig_media_id")
    yt_id = raw.get("yt_id") or raw.get("yt_video_id")
    if ig_id:
        out["ig_id"] = str(ig_id)
    if yt_id:
        out["yt_id"] = str(yt_id)
    return out


def migrate_history(h):
    """Migrates legacy v1-v3 history into lean schema v4 (preserving every topic and media id)."""
    raw_entries = h.get("entries") or []
    media_ids = list(h.get("media_ids") or [])
    clean_entries = []
    have_titles = set()
    have_slugs = set()

    for e in raw_entries:
        if not isinstance(e, dict):
            continue
        for aid in (e.get("asset_ids") or []):
            if aid:
                media_ids.append(str(aid))
        ce = _compact_entry(e)
        tk, sk = ce["title"].lower(), ce["slug"].lower()
        if not tk and not sk:
            continue
        if (tk and tk in have_titles) or (not tk and sk in have_slugs):
            continue
        clean_entries.append(ce)
        if tk:
            have_titles.add(tk)
        if sk:
            have_slugs.add(sk)

    added = 0
    for p in h.get("posts", []) or []:
        if not isinstance(p, dict):
            continue
        title = str(p.get("topic", "")).strip()
        if not title or title.lower() in have_titles:
            continue
        ce = _compact_entry(p)
        clean_entries.append(ce)
        have_titles.add(title.lower())
        if ce["slug"]:
            have_slugs.add(ce["slug"].lower())
        added += 1

    for t in h.get("topics", []) or []:
        t = str(t).strip()
        if t and t.lower() not in have_titles:
            clean_entries.append(_compact_entry({"title": t}))
            have_titles.add(t.lower())
            added += 1

    for s in h.get("core_subjects", []) or []:
        s = str(s).strip()
        if s and s.lower() not in have_slugs:
            clean_entries.append(_compact_entry({"slug": s}))
            have_slugs.add(s.lower())
            added += 1

    # Deduplicate media_ids while preserving recency order
    seen_m, dedup_m = set(), []
    for mid in media_ids:
        if mid and mid not in seen_m:
            seen_m.add(mid)
            dedup_m.append(mid)

    # Preserve legacy archetype list if present on entries
    legacy_archs = [str(a) for a in (h.get("archetypes") or []) if a]
    if legacy_archs and clean_entries and not any(e.get("archetype") for e in clean_entries):
        for e, a in zip(clean_entries[-len(legacy_archs):], legacy_archs):
            e["archetype"] = a[:80]

    h.clear()
    h["schema_version"] = HISTORY_SCHEMA_VERSION
    h["entries"] = clean_entries[-1500:]
    h["media_ids"] = dedup_m[-2500:]
    return added


def save_history(history, path=None):
    path = path or HISTORY_FILE
    out = {
        "schema_version": HISTORY_SCHEMA_VERSION,
        "entries": [ _compact_entry(e) for e in (history.get("entries") or [])[-1500:] ],
        "media_ids": list(dict.fromkeys(history.get("media_ids") or []))[-2500:],
    }
    atomic_write_json(path, out)


_STOP = set(
    "the a an of and in on to for with from by at is are was were be this that these those it its into over "
    "under about as or vs why how what when who which can could will just than then there their our your you "
    "we they has have had not no yes new".split()
)
_GENERIC = set(
    "space universe cosmic cosmos star stars planet planets galaxy galaxies black hole holes earth sun solar "
    "system moon mars nasa telescope astronomy astrophysics deep real mystery secret secrets hidden truth "
    "scientists science discovery discovered found shocking strange weird insane crazy actually really "
    "biggest largest smallest fastest most every ever".split()
)

ENTITY_ALIASES = {
    "mercury": ["mercury", "budh", "बुध"],
    "venus": ["venus", "shukra", "शुक्र"],
    "earth": ["earth", "prithvi", "पृथ्वी", "धरती"],
    "moon": ["moon", "lunar", "chandrama", "चंद्रमा", "चन्द्रमा", "चाँद", "चांद"],
    "mars": ["mars", "martian", "mangal", "मंगल"],
    "jupiter": ["jupiter", "jovian", "brihaspati", "बृहस्पति", "बृहस्पती"],
    "saturn": ["saturn", "shani", "शनि"],
    "uranus": ["uranus", "अरुण"],
    "neptune": ["neptune", "वरुण"],
    "pluto": ["pluto", "प्लूटो"],
    "sun": ["sun", "surya", "suraj", "सूर्य", "सूरज"],
    "europa": ["europa", "यूरोपा"],
    "enceladus": ["enceladus"],
    "titan": ["titan"],
    "io": ["io", "io volcano", "jupiter's io", "moon io"],
    "ganymede": ["ganymede"],
    "callisto": ["callisto"],
    "triton": ["triton"],
    "phobos": ["phobos"],
    "deimos": ["deimos"],
    "charon": ["charon"],
    "ceres": ["ceres"],
    "vesta": ["vesta"],
    "olympus mons": ["olympus mons"],
    "valles marineris": ["valles marineris"],
    "great red spot": ["great red spot"],
    "saturn rings": ["saturn's rings", "saturn rings", "rings of saturn"],
    "hexagon storm": ["saturn hexagon", "hexagon"],
    "orion nebula": ["orion nebula"],
    "pillars of creation": ["pillars of creation", "eagle nebula"],
    "crab nebula": ["crab nebula"],
    "planet 9": ["planet 9", "planet nine", "planet x", "planet x2"],
    "betelgeuse": ["betelgeuse"],
    "proxima centauri": ["proxima centauri", "proxima b", "alpha centauri"],
    "trappist-1": ["trappist-1", "trappist"],
    "sagittarius a*": ["sagittarius a", "sgr a"],
    "m87": ["m87"],
    "andromeda": ["andromeda"],
    "milky way": ["milky way", "आकाशगंगा"],
    "oumuamua": ["oumuamua", "'oumuamua"],
    "voyager": ["voyager"],
    "jwst": ["jwst", "james webb", "webb telescope"],
    "hubble": ["hubble"],
    "gaia": ["gaia"],
    "bepicolombo": ["bepicolombo"],
    "iss": ["international space station", "iss"],
    "parker solar probe": ["parker solar probe", "parker probe"],
    "black hole": ["black hole", "blackhole", "ब्लैक होल", "कृष्ण विवर"],
    "neutron star": ["neutron star"],
    "magnetar": ["magnetar"],
    "pulsar": ["pulsar"],
    "white dwarf": ["white dwarf"],
    "supernova": ["supernova"],
    "quasar": ["quasar"],
    "nebula": ["nebula"],
    "dark matter": ["dark matter"],
    "dark energy": ["dark energy"],
    "big bang": ["big bang"],
    "cmb": ["cosmic microwave background", "cmb"],
    "kuiper belt": ["kuiper belt"],
    "oort cloud": ["oort cloud"],
    "asteroid belt": ["asteroid belt"],
    "apophis": ["apophis"],
    "bennu": ["bennu"],
    "halley": ["halley"],
    "gamma ray burst": ["gamma ray burst", "gamma-ray burst", "grb"],
    "solar flare": ["solar flare"],
    "aurora": ["aurora", "northern lights", "southern lights"],
    "comet": ["comet"],
    "asteroid": ["asteroid"],
    "exoplanet": ["exoplanet"],
    "rogue planet": ["rogue planet"],
    "wormhole": ["wormhole"],
    "time dilation": ["time dilation"],
    "gravitational waves": ["gravitational wave"],
    "starlink": ["starlink"],
    "starship": ["starship"],
    "artemis": ["artemis"],
    "chandrayaan": ["chandrayaan"],
    "aditya-l1": ["aditya-l1", "aditya l1"],
    "gaganyaan": ["gaganyaan"],
    "bootes void": ["bootes void", "boötes void"],
    "ton 618": ["ton 618"],
    "stephenson 2-18": ["stephenson 2-18", "stephenson 218"],
    "great attractor": ["great attractor"],
}

ENTITY_PARENT = {
    "olympus mons": "mars",
    "valles marineris": "mars",
    "phobos": "mars",
    "deimos": "mars",
    "great red spot": "jupiter",
    "europa": "jupiter",
    "io": "jupiter",
    "ganymede": "jupiter",
    "callisto": "jupiter",
    "enceladus": "saturn",
    "titan": "saturn",
    "saturn rings": "saturn",
    "hexagon storm": "saturn",
    "triton": "neptune",
    "charon": "pluto",
    "orion nebula": "nebula",
    "pillars of creation": "nebula",
    "crab nebula": "nebula",
    "planet 9": "kuiper belt",
    "bepicolombo": "mercury",
    "sagittarius a*": "black hole",
    "m87": "black hole",
    "ton 618": "black hole",
    "magnetar": "neutron star",
    "pulsar": "neutron star",
    "solar flare": "sun",
    "aurora": "earth",
    "parker solar probe": "sun",
}
BROAD_ENTITIES = {
    "earth", "sun", "moon", "mars", "jupiter", "saturn", "uranus", "neptune",
    "milky way", "andromeda", "black hole", "exoplanet", "comet", "asteroid",
    "supernova", "nebula", "iss", "jwst", "hubble", "gaia", "voyager",
    "neutron star", "kuiper belt", "oort cloud", "dark matter", "dark energy",
    "solar flare", "aurora", "starship", "artemis",
}
SOLAR_BODIES = {
    "mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn",
    "uranus", "neptune", "pluto", "sun", "europa", "enceladus", "titan",
    "io", "ganymede", "callisto", "triton", "phobos", "ceres",
}


def _norm_text(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    return re.sub(r"[-_/]+", " ", s)


def _alias_regex(alias):
    if re.search(r"[ऀ-ॿ]", alias):
        return re.compile(re.escape(alias))
    return re.compile(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])")


_ALIAS_RX = [(ent, _alias_regex(_norm_text(a))) for ent, al in ENTITY_ALIASES.items() for a in al]


def find_entities(text):
    t = _norm_text(text)
    return {ent for ent, rx in _ALIAS_RX if rx.search(t)}


def primary_entity(text):
    ents = find_entities(text)
    if not ents:
        return ""
    parents = {ENTITY_PARENT.get(e) for e in ents}
    specific = [e for e in ents if e not in parents]
    pool = specific or list(ents)
    non_broad = [e for e in pool if e not in BROAD_ENTITIES]
    t = _norm_text(text)

    def first_pos(e):
        best = 10 ** 6
        for ent, rx in _ALIAS_RX:
            if ent == e:
                m = rx.search(t)
                if m:
                    best = min(best, m.start())
        return best

    return sorted(non_broad or pool, key=lambda e: (first_pos(e), e))[0]


def norm_subject(s):
    return " ".join(sorted(_distinct(s))) or _norm_text(s).strip()


def _tokens(s):
    toks = set()
    for t in re.findall(r"[a-z0-9]+", _norm_text(s)):
        if t in _STOP or len(t) <= 1:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        toks.add(t)
    return toks


def _distinct(s):
    return {t for t in _tokens(s) if t not in _GENERIC}


def _entry_view(e):
    title = str(e.get("title") or e.get("topic_title") or "")
    slug = str(e.get("slug") or e.get("core_subject_slug") or "")
    subj = str(e.get("subject") or e.get("canonical_subject") or "")
    phen = str(e.get("phenomenon") or "")
    ents_raw = e.get("key_entities") or []
    blob = " ".join([title, slug, subj, phen, " ".join(map(str, ents_raw))])
    prim = primary_entity(subj) or primary_entity(f"{slug} {title}") or ""
    return {
        "title": title,
        "slug": slug,
        "subject": norm_subject(subj) if subj else "",
        "primary": prim,
        "entities": find_entities(blob),
        "phen": _distinct(phen),
        "title_t": _distinct(title),
        "slug_t": _distinct(slug),
    }


def _entity_self_tokens(ent):
    toks = _tokens(ent)
    for alias in ENTITY_ALIASES.get(ent, []):
        if not _DEVANAGARI.search(alias):
            toks |= _tokens(alias)
    return toks


def find_duplicate(candidate, history):
    c = _entry_view(candidate)
    for past in history.get("entries", []):
        p = _entry_view(past)
        label = p["title"] or p["slug"]
        if c["primary"] and c["primary"] == p["primary"]:
            if c["primary"] not in BROAD_ENTITIES:
                return f"{label} (same subject: {c['primary']})"
            # For broad entities (e.g., JWST, Jupiter, Saturn, Black Hole), strip the entity's own
            # name tokens before checking whether the *angle/phenomenon* actually overlaps!
            self_toks = _entity_self_tokens(c["primary"])
            c_phen, p_phen = c["phen"] - self_toks, p["phen"] - self_toks
            c_tit, p_tit = c["title_t"] - self_toks, p["title_t"] - self_toks
            c_slg, p_slg = c["slug_t"] - self_toks, p["slug_t"] - self_toks
            phen_ov = c_phen & p_phen
            tit_ov = c_tit & p_tit
            slg_ov = c_slg & p_slg
            if (
                len(phen_ov) >= 2
                or (phen_ov and len(phen_ov) / max(1, min(len(c_phen), len(p_phen))) >= 0.45)
                or len(tit_ov) >= 2
                or len(slg_ov) >= 2
                or (tit_ov and slg_ov)
            ):
                return f"{label} (same subject+angle: {c['primary']})"
        if c["subject"] and p["subject"] and c["subject"] == p["subject"]:
            if c["primary"] not in BROAD_ENTITIES:
                return f"{label} (same canonical subject)"
        if c["phen"] and p["phen"]:
            inter = c["phen"] & p["phen"]
            if len(inter) >= 2 and len(inter) / len(c["phen"] | p["phen"]) >= 0.5:
                return f"{label} (same phenomenon: {' '.join(sorted(inter))})"
        cs = c["slug_t"] | (set(c["subject"].split()) - (_entity_self_tokens(c["primary"]) if c["primary"] in BROAD_ENTITIES else set()))
        ps = p["slug_t"] | (set(p["subject"].split()) - (_entity_self_tokens(p["primary"]) if p["primary"] in BROAD_ENTITIES else set()))
        if cs and ps:
            inter = cs & ps
            if len(inter) >= 2 and len(inter) / max(1, min(len(cs), len(ps))) >= 0.6:
                return f"{label} (slug overlap: {' '.join(sorted(inter))})"
        if c["title_t"] and p["title_t"]:
            inter = c["title_t"] & p["title_t"]
            if len(inter) >= 3 or len(inter) / len(c["title_t"] | p["title_t"]) >= 0.5:
                return f"{label} (title overlap: {' '.join(sorted(inter))})"
    return None


def history_digest(history, cap_chars=3800):
    """Token-efficient plain list of covered topics only (no timestamps, URLs, or media IDs)."""
    items = []
    for e in reversed(history.get("entries", [])):
        subj = str(e.get("subject") or e.get("canonical_subject") or "").strip()
        t = str(e.get("title") or e.get("slug") or "").strip()
        if not t:
            continue
        line = f"- {t}" + (f" ({subj})" if subj and subj.lower() not in t.lower() else "")
        items.append(line)
    out, n = [], 0
    for it in items:
        if n + len(it) + 1 > cap_chars:
            break
        out.append(it)
        n += len(it) + 1
    return "\n".join(out) or "None yet"


# ==========================================================================================
# 3. LIVE TREND SIGNALS (Instagram Reels + YouTube Trending/Viral + Space RSS Backup)
# ==========================================================================================
RSS_FEEDS = [
    ("NASA", host("www", "nasa", "gov") + "/news-release/feed/"),
    ("Space.com", host("www", "space", "com") + "/feeds/all"),
    ("Universe Today", host("www", "universetoday", "com") + "/feed/"),
    ("Phys.org", host("phys", "org") + "/rss-feed/space-news/"),
    ("ScienceDaily", host("www", "sciencedaily", "com") + "/rss/space_time.xml"),
    ("EarthSky", host("earthsky", "org") + "/feed/"),
    ("ESA", host("www", "esa", "int") + "/rssfeed/Our_Activities/Space_Science"),
    ("Sky & Telescope", host("skyandtelescope", "org") + "/astronomy-news/feed/"),
]

YT_SPACE_CHANNELS = [
    ("NASA", "UCLA_DiR1FfKNvjuUpBHmylQ"),
    ("Astrum", "UC-9b7aDP6ZN0coj9-xFnrtw"),
    ("Anton Petrov", "UCciQ8wFcVoIIMi-lfu8-cjQ"),
    ("PBS Space Time", "UC7_gcs09iThXybpVgjHZ_7g"),
    ("Dr. Becky", "UCYNbYGl89UUowy8oXkipC-Q"),
    ("Cool Worlds", "UCGHZpIpAWJQ-Jy_CeZqTFeg"),
    ("Fraser Cain", "UCogrSQkBJn1cm0N9XgaawKA"),
    ("Scott Manley", "UCxzC4EngIsMrPmbm6Nx28Fw"),
    ("Kurzgesagt", "UCsXVk37bltHxD1rDPwtNM8Q"),
]

IG_SPACE_HASHTAGS = [
    "space", "astronomy", "astrophysics", "nasa", "spacefacts",
    "cosmos", "universe", "blackhole", "solarsystem", "isro",
    "jwst", "galaxy", "exoplanet", "sciencefacts",
]

SPACE_SIGNAL_RX = re.compile(
    r"\b(space|nasa|isro|esa|spacex|starship|rocket|launch|orbit|satellite|iss|astronaut|cosmonaut|"
    r"moon|lunar|chandrayaan|artemis|mars|martian|venus|mercury|jupiter|saturn|uranus|neptune|pluto|"
    r"exoplanet|planet|asteroid|comet|meteor|meteorite|eclipse|solstice|equinox|aurora|solar|sun|"
    r"sunspot|flare|coronal|black hole|neutron star|magnetar|pulsar|supernova|nova|nebula|galaxy|"
    r"milky way|andromeda|jwst|james webb|hubble|telescope|observatory|cosmos|cosmic|universe|"
    r"dark matter|dark energy|big bang|relativity|gravity|gravitational|wormhole|quasar|star|"
    r"constellation|gaganyaan|aditya|voyager|parker|cassini|perseverance|curiosity|apophis|bennu|"
    r"kuiper|oort|europa|enceladus|titan|io|ganymede|betelgeuse|interstellar|astrophysics|astronomy|"
    r"gaia|chandra|bepicolombo|white dwarf|red giant|brown dwarf|protostar|accretion|spacetime)\b",
    re.I,
)
PSEUDOSCIENCE_RX = re.compile(r"\b(ufo|ufos|uap|alien abduction|ancient aliens|flat earth|horoscope|astrology|zodiac)\b", re.I)


def is_valid_space_signal(text):
    t = str(text or "")
    return bool(SPACE_SIGNAL_RX.search(t)) and not bool(PSEUDOSCIENCE_RX.search(t))


def _yt_api_get(endpoint, params):
    """Calls YouTube Data API v3 using YT OAuth token first, falling back to Google API key (silences repeats)."""
    global _YT_OAUTH_BLOCKED, _YT_KEY_BLOCKED
    q = dict(params)
    if YT_TOKEN_JSON and not _YT_OAUTH_BLOCKED:
        try:
            headers = {"Authorization": f"Bearer {yt_access_token()}"}
            r = http_get(f"{URL_GOOGLE_API}/youtube/v3/{endpoint}", headers=headers, params=q, timeout=12)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                _YT_OAUTH_BLOCKED = True
            log(f"[Signals] YouTube OAuth {endpoint} HTTP {r.status_code}; trying fallback...")
        except Exception as e:
            _YT_OAUTH_BLOCKED = True
            log(f"[Signals] YouTube OAuth skipped ({redact(e)[:80]})")
    if GEMINI_KEYS and not _YT_KEY_BLOCKED:
        try:
            q["key"] = GEMINI_KEYS[0]
            r = http_get(f"{URL_GOOGLE_API}/youtube/v3/{endpoint}", params=q, timeout=12)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                _YT_KEY_BLOCKED = True
            log(f"[Signals] YouTube API key {endpoint} HTTP {r.status_code}; using space creator RSS")
        except Exception as e:
            _YT_KEY_BLOCKED = True
            log(f"[Signals] YouTube key skipped: {redact(e)[:80]}")
    return None


def fetch_youtube_space_trends():
    """Fetches trending & viral space videos/Shorts from YouTube Data API v3 + pure-astronomy creator RSS."""
    items, seen = [], set()

    # 1. Official YouTube Trending (Science & Technology = category 28) across IN and US
    for region in ("IN", "US"):
        data = _yt_api_get(
            "videos",
            {
                "part": "snippet,statistics",
                "chart": "mostPopular",
                "videoCategoryId": "28",
                "regionCode": region,
                "maxResults": 25,
            },
        )
        for v in (data or {}).get("items", []):
            vid = v.get("id", "")
            snip = v.get("snippet") or {}
            title = (snip.get("title") or "").strip()
            desc = (snip.get("description") or "")[:200]
            if not title or vid in seen or not is_valid_space_signal(f"{title} {desc}"):
                continue
            seen.add(vid)
            views = int((v.get("statistics") or {}).get("viewCount", 0) or 0)
            items.append({
                "title": title,
                "channel": snip.get("channelTitle", ""),
                "views": views,
                "url": f"{URL_YOUTUBE}/watch?v={vid}",
                "tag": f"YT Trending ({region})",
            })

    # 2. High-view viral space videos/Shorts from the last 7 days
    since = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    sdata = _yt_api_get(
        "search",
        {
            "part": "snippet",
            "type": "video",
            "order": "viewCount",
            "publishedAfter": since,
            "q": "space OR astronomy OR NASA OR ISRO OR black hole",
            "maxResults": 15,
        },
    )
    for v in (sdata or {}).get("items", []):
        vid = (v.get("id") or {}).get("videoId", "")
        snip = v.get("snippet") or {}
        title = (snip.get("title") or "").strip()
        if not title or vid in seen or not is_valid_space_signal(title):
            continue
        seen.add(vid)
        items.append({
            "title": title,
            "channel": snip.get("channelTitle", ""),
            "views": 0,
            "url": f"{URL_YOUTUBE}/watch?v={vid}",
            "tag": "YT Viral 7d",
        })

    # 3. Zero-quota RSS from top pure-astronomy YouTube channels (strictly filtered to space!)
    if len(items) < 10:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for cname, cid in rotated(YT_SPACE_CHANNELS)[:6]:
            try:
                r = http_get(f"{URL_YOUTUBE}/feeds/videos.xml", params={"channel_id": cid}, timeout=10)
                if r.status_code != 200:
                    continue
                root = ET.fromstring(r.content)
                for entry in root.findall("atom:entry", ns)[:4]:
                    title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
                    link_el = entry.find("atom:link", ns)
                    href = link_el.attrib.get("href", "") if link_el is not None else ""
                    if title and href not in seen and is_valid_space_signal(title):
                        seen.add(href)
                        items.append({
                            "title": title,
                            "channel": cname,
                            "views": 0,
                            "url": href,
                            "tag": "YT Space Creator",
                        })
            except Exception:
                continue

    items.sort(key=lambda x: x.get("views", 0), reverse=True)
    return items[:18]


def fetch_instagram_space_trends():
    """
    Fetches top-performing Instagram Reels/posts via Graph API hashtag top_media.
    Uses 3 rotating hashtags/day (<= 21 unique tags/week, safely inside Meta's 30/7d limit).
    """
    if not (IG_USER_ID and IG_ACCESS_TOKEN):
        return []
    graph_root, _ = ig_roots()
    reels, seen = [], set()

    for tag in rotated(IG_SPACE_HASHTAGS)[:3]:
        try:
            sr = http_get(
                f"{graph_root}/{IG_API_VERSION}/ig_hashtag_search",
                params={"user_id": IG_USER_ID, "q": tag, "access_token": IG_ACCESS_TOKEN},
                timeout=12,
            )
            sdata = sr.json() if sr.status_code == 200 else {}
            hid = ((sdata.get("data") or [{}])[0]).get("id")
            if not hid:
                err_msg = ((sr.json().get("error") or {}).get("message") or f"HTTP {sr.status_code}")
                log(f"[Signals] IG hashtag search skipped ({redact(err_msg)[:100]})")
                break

            mr = http_get(
                f"{graph_root}/{IG_API_VERSION}/{hid}/top_media",
                params={
                    "user_id": IG_USER_ID,
                    "fields": "id,caption,media_type,like_count,comments_count,permalink",
                    "limit": 12,
                    "access_token": IG_ACCESS_TOKEN,
                },
                timeout=12,
            )
            if mr.status_code != 200:
                continue
            for post in mr.json().get("data", []):
                pid = post.get("id")
                cap = re.sub(r"#\w+", "", post.get("caption") or "").strip()
                cap = re.sub(r"\s+", " ", cap)[:180]
                if not cap or pid in seen or not is_valid_space_signal(cap):
                    continue
                seen.add(pid)
                likes = int(post.get("like_count", 0) or 0)
                comments = int(post.get("comments_count", 0) or 0)
                is_reel = post.get("media_type") == "VIDEO"
                score = (likes + comments * 3) * (1.5 if is_reel else 1.0)
                reels.append({
                    "hook_caption": cap,
                    "hashtag": f"#{tag}",
                    "media_type": post.get("media_type", ""),
                    "engagement": likes + comments,
                    "permalink": post.get("permalink", ""),
                    "_rank": score,
                })
        except Exception as e:
            log(f"[Signals] IG trends skipped: {redact(e)[:100]}")
            break

    reels.sort(key=lambda x: x.pop("_rank", 0), reverse=True)
    return reels[:12]


def fetch_rss_headlines():
    out = []
    for name, url in RSS_FEEDS:
        try:
            r = http_get(url, timeout=12)
            if r.status_code != 200:
                log(f"[Signals] {name} RSS HTTP {r.status_code}")
                continue
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:7]:
                t = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                if t and is_valid_space_signal(t):
                    out.append({"title": t, "link": link, "source": name})
        except Exception as e:
            log(f"[Signals] {name} RSS failed: {redact(e)[:120]}")
    return out[:45]


def fetch_hn_space():
    cutoff = int(time.time()) - 3 * 86400
    seen = {}
    for q in ["NASA", "space telescope", "asteroid", "astronomers", "black hole", "Mars", "exoplanet"]:
        try:
            r = http_get(
                f"{URL_HN}/api/v1/search",
                params={
                    "query": q,
                    "tags": "story",
                    "hitsPerPage": 6,
                    "numericFilters": f"created_at_i>{cutoff},points>25",
                },
                timeout=10,
            )
            for h in r.json().get("hits", []):
                if h.get("title"):
                    seen[h["objectID"]] = (h.get("points", 0), h["title"], h.get("url") or "")
        except Exception:
            continue
    ranked = sorted(seen.values(), reverse=True)[:12]
    return [
        {"title": f"{t} ({p} pts)", "link": u, "source": "Hacker News"}
        for p, t, u in ranked if is_valid_space_signal(t)
    ]


def filter_fresh_signals(signals, history):
    """Drops signals that already clash with history.json BEFORE sending to Gemini (saves tokens & retries)."""
    out = {}
    dropped = 0
    for key, text_field in (("instagram", "hook_caption"), ("youtube", "title"), ("headlines", "title"), ("hn", "title")):
        kept = []
        for item in (signals.get(key) or []):
            t = str(item.get(text_field, "")).strip()
            if not t:
                continue
            if find_duplicate({"title": t}, history):
                dropped += 1
                continue
            kept.append(item)
        out[key] = kept
    if dropped:
        log(f"[Signals] Pre-filtered {dropped} already-covered signal(s) against history")
    return out


def gather_signals():
    """Gathers live Instagram, YouTube, Space RSS, and Hacker News signals without using Gemini quota."""
    jobs = {
        "instagram": fetch_instagram_space_trends,
        "youtube": fetch_youtube_space_trends,
        "headlines": fetch_rss_headlines,
        "hn": fetch_hn_space,
    }
    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {k: ex.submit(fn) for k, fn in jobs.items()}
        for k, f in futs.items():
            try:
                results[k] = f.result(timeout=60)
            except Exception as e:
                log(f"[Signals] {k} failed: {redact(e)[:120]}")
                results[k] = []

    ig_list = results.get("instagram") or []
    yt_list = results.get("youtube") or []
    log(
        f"[Signals] instagram={len(ig_list)}, "
        f"youtube={len(yt_list)}, "
        f"headlines={len(results.get('headlines') or [])}, "
        f"hn={len(results.get('hn') or [])}"
    )
    if ig_list:
        log(f"[Signals] Top IG space reels: {', '.join(x['hook_caption'][:45] for x in ig_list[:3])}")
    if yt_list:
        log(f"[Signals] Top YT space trends: {', '.join(x['title'][:45] for x in yt_list[:3])}")
    return results


# ==========================================================================================
# 4. GEMINI ENGINE (free tier only; bounded failover across keys & models)
# ==========================================================================================
class GeminiHTTPError(RuntimeError):
    def __init__(self, status, body, retry_after=None):
        super().__init__(f"HTTP {status}: {body[:200]}")
        self.status = status
        self.body = body
        self.retry_after = retry_after


def _candidate_text(data):
    cands = data.get("candidates") or []
    if not cands:
        raise ValueError(f"no candidates ({str(data.get('promptFeedback'))[:100]})")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise ValueError(f"empty text (finishReason={cands[0].get('finishReason')})")
    return text


def _send_gemini(model, key, prompt, json_mode=True, timeout=150):
    gen = {}
    if json_mode:
        gen["responseMimeType"] = "application/json"
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if gen:
        payload["generationConfig"] = gen
    url = f"{URL_AI_STUDIO}/v1beta/models/{model}:generateContent"
    res = requests.post(
        url,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        json=payload,
        timeout=timeout,
    )
    if res.status_code != 200:
        ra = res.headers.get("Retry-After")
        raise GeminiHTTPError(res.status_code, redact(res.text), float(ra) if ra and ra.isdigit() else None)
    return res.json()


def _extract_json(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        a, b = cleaned.find("{"), cleaned.rfind("}")
        if a == -1 or b <= a:
            raise ValueError("no JSON object in model output")
        obj = json.loads(cleaned[a:b + 1])
    if not isinstance(obj, dict):
        raise ValueError("model returned JSON that is not an object")
    return obj


def discover_models():
    """Filters configured models against models.list (free metadata call)."""
    global GEMINI_MODELS, _MODELS_DISCOVERED
    if _MODELS_DISCOVERED or not GEMINI_KEYS:
        return
    _MODELS_DISCOVERED = True
    try:
        names, token = set(), None
        for _ in range(5):
            params = {"pageSize": 200}
            if token:
                params["pageToken"] = token
            r = requests.get(
                f"{URL_AI_STUDIO}/v1beta/models",
                params=params,
                headers={"x-goog-api-key": GEMINI_KEYS[0]},
                timeout=20,
            )
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            d = r.json()
            for m in d.get("models", []):
                if "generateContent" in (m.get("supportedGenerationMethods") or []):
                    names.add(str(m.get("name", "")).replace("models/", ""))
            token = d.get("nextPageToken")
            if not token:
                break
        ok = [m for m in GEMINI_MODELS if m in names]
        missing = [m for m in GEMINI_MODELS if m not in names]
        if missing:
            log(f"[Gemini] Not offered to key (skipped): {', '.join(missing)}")
        if ok:
            GEMINI_MODELS = ok
        log(f"[Gemini] Available free-tier models: {', '.join(GEMINI_MODELS)}")
    except Exception as e:
        log(f"[Gemini] Model discovery skipped ({redact(e)[:100]}); using configured list.")


def call_gemini_json(prompt):
    """
    Bounded failover across (model, key) combinations:
      - Tries locked working (model, key) first if one already succeeded in this run.
      - On HTTP 429, marks that (model, key) failed and tries the next model/key (up to MAX_GEMINI_ATTEMPTS).
      - On HTTP 404 / unsupported model, marks the model dead across all keys.
      - On HTTP 400 (e.g. responseMimeType unsupported), retries once without JSON mime type.
      - Never sleeps more than 2s and never exceeds MAX_GEMINI_ATTEMPTS total HTTP calls.
    """
    global LOCKED_COMBO, GEMINI_EXHAUSTED
    if GEMINI_EXHAUSTED:
        raise RuntimeError("Gemini quota exhausted across attempted keys/models")
    if not GEMINI_KEYS:
        raise RuntimeError("No GEMINI_API_KEYS provided in environment.")

    keys = rotated(GEMINI_KEYS)
    models = [m for m in GEMINI_MODELS if m not in DEAD_MODELS]
    if not models:
        raise RuntimeError("No usable Gemini models configured")

    candidates = []
    if LOCKED_COMBO and LOCKED_COMBO not in FAILED_COMBOS and LOCKED_COMBO[0] not in DEAD_MODELS:
        candidates.append(LOCKED_COMBO)
    for m in models:
        for k in keys:
            pair = (m, k)
            if pair not in candidates and pair not in FAILED_COMBOS:
                candidates.append(pair)

    attempts_used = 0
    last_error = "no candidates available"

    for model, key in candidates:
        if model in DEAD_MODELS or (model, key) in FAILED_COMBOS:
            continue
        if attempts_used >= MAX_GEMINI_ATTEMPTS:
            break
        attempts_used += 1
        key_tag = f"key#{GEMINI_KEYS.index(key) + 1}" if key in GEMINI_KEYS else "key"
        try:
            data = _send_gemini(model, key, prompt, json_mode=True, timeout=150)
            result = _extract_json(_candidate_text(data))
            LOCKED_COMBO = (model, key)
            log(f"[Gemini] Success via {model} ({key_tag})")
            return result
        except GeminiHTTPError as e:
            last_error = f"{model} ({key_tag}): HTTP {e.status}"
            body_low = e.body.lower()
            if e.status == 429:
                FAILED_COMBOS.add((model, key))
                log(f"[Gemini] {model} ({key_tag}) HTTP 429 (quota/rate limit); failing over...")
                time.sleep(1.0)
                continue
            if e.status in (401, 403):
                for m_all in models:
                    FAILED_COMBOS.add((m_all, key))
                log(f"[Gemini] {key_tag} unauthorized (HTTP {e.status}); skipping key")
                continue
            if e.status == 404 or (e.status == 400 and ("model" in body_low or "not found" in body_low)):
                DEAD_MODELS.add(model)
                log(f"[Gemini] Model {model} unsupported/not found; skipping model")
                continue
            if e.status == 400 and attempts_used < MAX_GEMINI_ATTEMPTS:
                attempts_used += 1
                try:
                    data = _send_gemini(model, key, prompt, json_mode=False, timeout=150)
                    result = _extract_json(_candidate_text(data))
                    LOCKED_COMBO = (model, key)
                    log(f"[Gemini] Success via {model} ({key_tag}, plain JSON mode)")
                    return result
                except Exception as e2:
                    FAILED_COMBOS.add((model, key))
                    last_error = f"{model} ({key_tag}): {redact(e2)[:120]}"
                    continue
            if e.status in (500, 502, 503, 504):
                FAILED_COMBOS.add((model, key))
                log(f"[Gemini] {model} ({key_tag}) transient HTTP {e.status}; trying next fallback...")
                time.sleep(1.5)
                continue
            FAILED_COMBOS.add((model, key))
        except (ValueError, json.JSONDecodeError) as e:
            FAILED_COMBOS.add((model, key))
            last_error = f"{model} ({key_tag}) invalid JSON: {redact(e)[:120]}"
            log(f"[Gemini] {last_error}")
        except Exception as e:
            FAILED_COMBOS.add((model, key))
            last_error = f"{model} ({key_tag}) network error: {redact(e)[:120]}"
            log(f"[Gemini] {last_error}")

    GEMINI_EXHAUSTED = True
    raise RuntimeError(f"Gemini unavailable after {attempts_used} attempt(s) ({last_error})")


# ==========================================================================================
# 5. STORYBOARD & VIRAL INSTA / YT TREND SELECTION
# ==========================================================================================
ARCHETYPES = [
    "Myth-Breaker Hook (challenge a common belief people take for granted, break it in line 1, then unfold the wild real space truth)",
    "Relatable What-If / Survival (put the viewer directly inside the cosmic event — what they would see, hear, or feel first-hand)",
    "Impossible Paradox (start with two facts that sound like they cannot both be true, then connect them step by step)",
    "Cosmic Glitch / Unsolved Mystery (something real in the sky that breaks normal logic and leaves viewers questioning reality)",
    "Hidden Threat / Ticking Clock (a real cosmic countdown or invisible force quietly affecting Earth, our Moon, or the Sun)",
    "Extreme Alien World (compare a bizarre real planet/moon directly to everyday life on Earth so it feels instantly relatable)",
]


def choose_archetype(history):
    used = [e.get("archetype", "") for e in (history.get("entries") or []) if e.get("archetype")]
    if not used:
        used = history.get("archetypes", [])
    last_idx = {a: max([i for i, x in enumerate(used) if x == a or a.startswith(x)], default=-1) for a in ARCHETYPES}
    order = rotated(ARCHETYPES)
    return sorted(order, key=lambda a: last_idx[a])[0]


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_ASCII_MAP = {
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
    "…": "...", "×": "x", "°": " deg", "−": "-",
}

PRONUNCIATION = [
    (r"\bJWST\b", "James Webb Space Telescope"),
    (r"\bNASA\b", "नासा"),
    (r"\bISRO\b", "इसरो"),
    (r"\bESA\b", "E S A"),
    (r"\bISS\b", "I S S"),
    (r"\bAU\b", "astronomical units"),
    (r"(\d)\s*km/s\b", r"\1 kilometers per second"),
    (r"(\d)\s*km\b", r"\1 kilometers"),
    (r"(\d)\s*°C\b", r"\1 degrees Celsius"),
    (r"(\d)\s*%", r"\1 percent"),
    (r"\bSgr A\*", "Sagittarius A star"),
    (r"\bvs\.?\b", "versus"),
]


def spoken_text(narration):
    t = narration
    for pat, rep in PRONUNCIATION:
        t = re.sub(pat, rep, t)
    t = re.sub(r"\.{2,}|…", ",", t)
    t = re.sub(r"\s*[—–]\s*", ", ", t)
    t = re.sub(r"[\"“”*_#`]", "", t)
    t = re.sub(r",\s*,+", ",", t)
    return re.sub(r"\s+", " ", t).strip()


def screen_text(value, fallback="SPACE FACT"):
    """Sanitizes on-screen captions to clean printable ASCII."""
    s = unicodedata.normalize("NFKC", str(value or ""))
    for k, v in _ASCII_MAP.items():
        s = s.replace(k, v)
    s = s.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9 ,.!?%()+/'-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -,.!?/")
    if not s:
        s = unicodedata.normalize("NFKC", str(fallback or "SPACE FACT"))
        s = s.encode("ascii", "ignore").decode("ascii")
        s = re.sub(r"[^A-Za-z0-9 ,.!?%()+/'-]", " ", s)
        s = re.sub(r"\s+", " ", s).strip(" -,.!?/")
    return s or "SPACE FACT"


def estimate_seconds(narration):
    words = len(narration.split())
    return round(0.25 + words / 2.6, 2)


ABSTRACT_QUERY = {
    "time", "silence", "gravity", "fear", "mystery", "infinity",
    "death", "existence", "space", "universe", "cosmos", "science",
}
MEDIA_KINDS = ("video", "image", "diagram")
DIAGRAM_KINDS = ("body", "comparison", "text")


def _clean_queries(qs, subject):
    if isinstance(qs, str):
        qs = [qs]
    out = []
    for q in qs or []:
        q = re.sub(r"[^A-Za-z0-9 \-]", " ", str(q)).strip().lower()
        q = " ".join(q.split()[:5])
        if q and q not in ABSTRACT_QUERY and q not in out:
            out.append(q)
    subj = subject.lower()
    if subj and not any(subj in q or any(w in q.split() for w in subj.split() if len(w) > 3) for q in out):
        out.insert(0, subj)
    return out[:3]


def check_script(data, n_scenes=None):
    """Normalizes model output into a clean, render-ready storyboard without brittle rejections."""
    n_scenes = n_scenes or NUM_SCENES
    if not isinstance(data, dict):
        return None, ["storyboard response is not an object"]
    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        return None, ["storyboard has no scenes"]

    topic = str(data.get("topic_title") or data.get("title") or "Space Discovery").strip()
    canonical = str(data.get("canonical_subject") or data.get("core_subject_slug") or topic).strip().lower()
    phenomenon = str(data.get("phenomenon") or data.get("angle") or topic).strip()

    if len(raw_scenes) > n_scenes:
        raw_scenes = raw_scenes[:n_scenes]
    elif len(raw_scenes) < n_scenes:
        closing_lines = [
            f"और यही वजह है कि {screen_text(canonical, 'space')} की यह discovery science को बदल रही है।",
            "सोचो हमारे universe में अभी और कितने ऐसे secrets छिपे हुए हैं।",
        ]
        while len(raw_scenes) < n_scenes:
            idx_extra = len(raw_scenes) - 1
            raw_scenes.append({
                "narration": closing_lines[idx_extra % len(closing_lines)],
                "caption_en": "More secrets await in deep space",
                "purpose": "loop",
                "subject": screen_text(canonical, "Space"),
                "visual_concept": f"Deep space view of {screen_text(canonical, 'cosmos')}",
                "visual_keywords": [screen_text(canonical, "space").lower(), "cosmos", "stars"],
                "search_queries": [screen_text(canonical, "galaxy").lower(), "deep space stars"],
                "media": "video",
            })

    scenes = []
    for i, raw in enumerate(raw_scenes):
        s = raw if isinstance(raw, dict) else {}
        narr = re.sub(r"[#*_`]+", "", str(s.get("narration") or "")).strip()
        narr = re.sub(r"\s+", " ", narr)
        if not narr:
            return None, [f"scene {i + 1} narration is empty"]
        subject = screen_text(s.get("subject"), screen_text(canonical, "Space"))
        visual = str(s.get("visual_concept") or "").strip()
        if not visual:
            visual = f"Real space visual of {subject} illustrating: {screen_text(narr, subject)}"

        kws = []
        for item in (s.get("visual_keywords") or []):
            val = screen_text(item, "")
            if val and val.lower() not in [x.lower() for x in kws]:
                kws.append(val.lower())
        for token in re.findall(r"[A-Za-z0-9-]+", subject.lower() + " " + visual.lower()):
            if len(token) > 2 and token not in kws:
                kws.append(token)
            if len(kws) >= 5:
                break
        if len(kws) < 2:
            kws.extend(["space", "astronomy"])

        queries = _clean_queries(s.get("search_queries"), subject)
        if not queries:
            queries = [subject.lower(), f"{subject.lower()} space"]

        cap = screen_text(s.get("caption_en"), subject)[:120].strip() or subject

        # Scene N-1 can be fullscreen host finale; other scenes always prefer real video/image
        media = str(s.get("media", "video")).lower().strip()
        if media not in ("video", "image"):
            media = "image" if i in IMAGE_SCENES else "video"
        if i in IMAGE_SCENES and media == "video":
            media = "image"

        dg = s.get("diagram") if isinstance(s.get("diagram"), dict) else {}
        dkind = str(dg.get("kind", "text")).lower()
        if dkind not in DIAGRAM_KINDS:
            dkind = "text"
        labels = [screen_text(lbl, "").upper() for lbl in (dg.get("labels") or [])[:3] if screen_text(lbl, "")]
        if not labels:
            labels = [subject.upper()]
        try:
            ratio = max(0.05, min(1.0, float(dg.get("ratio", 0.5) or 0.5)))
        except (TypeError, ValueError):
            ratio = 0.5

        scenes.append({
            "index": i,
            "narration": narr,
            "spoken": spoken_text(narr),
            "caption_en": cap,
            "purpose": str(s.get("purpose") or "reveal").strip()[:200],
            "fact_ref": str(s.get("fact_ref") or "").strip()[:120],
            "subject": subject,
            "visual_concept": visual[:300],
            "visual_keywords": kws[:6],
            "search_queries": queries,
            "media": media,
            "diagram": {"kind": dkind, "labels": labels[:3], "ratio": ratio},
            "estimated_seconds": estimate_seconds(narr),
        })

    caption = str(data.get("instagram_caption") or "").strip()
    tags = []
    for tag in re.findall(r"#[A-Za-z0-9_]+", caption):
        if tag.lower() not in [x.lower() for x in tags]:
            tags.append(tag)
    body = re.sub(r"#[A-Za-z0-9_]+", "", caption).strip()
    if len(body) < 20:
        body = f"{topic} ka sabse mind-blowing part ye hai. Tumhe iska kaunsa fact sabse surprising laga?"
    if len(tags) < 3:
        defaults = ["#space", "#astronomy", "#science", "#spacefacts", "#universe"]
        tags.extend(t for t in defaults if t.lower() not in [x.lower() for x in tags])
    clean_caption = (body + "\n\n" + " ".join(tags[:5])).strip()[:2200]

    hook = screen_text(data.get("on_screen_hook"), f"{topic} SPACE FACT")
    hook = re.sub(r"[^A-Za-z0-9 '?!%\-.,]", "", hook).strip().upper()
    hook = " ".join(hook.split()[:6]) or "SPACE DISCOVERY"

    sources = [u for u in (data.get("sources") or []) if isinstance(u, str) and u.startswith(("http://", "https://"))]
    clean = {
        "topic_title": topic,
        "core_subject_slug": str(
            data.get("core_subject_slug") or re.sub(r"[^a-z0-9]+", "-", canonical)
        ).strip("-"),
        "canonical_subject": canonical,
        "phenomenon": phenomenon,
        "key_entities": [str(x) for x in (data.get("key_entities") or [])][:8],
        "angle": str(data.get("angle") or phenomenon).strip()[:240],
        "on_screen_hook": hook,
        "instagram_caption": clean_caption,
        "scenes": scenes,
        "sources": sources[:12],
    }
    return clean, []


_CLICHE_HOOK_RX = re.compile(
    r"^(did you know|kya aap jaa?nte|aaj hum baat|welcome back|have you ever wondered|in today'?s video|"
    r"let'?s talk about|scientists (just )?(found|discovered|say)|astronomers (just )?(found|discovered)|"
    r"nasa (just )?(found|discovered)|researchers (just )?(found|discovered)|in (deep )?space\b|in the universe\b)",
    re.I,
)


def _format_compact_signals(ig_trends, yt_trends, headlines, hn):
    """Formats live signals as dense 1-line entries (cuts prompt tokens ~60% vs raw JSON)."""
    ig_txt = "\n".join(
        f"IG{i}: {x.get('hook_caption', '')[:120]} ({x.get('hashtag', '')}, eng={x.get('engagement', 0)})"
        for i, x in enumerate(ig_trends)
    ) or "None"
    yt_txt = "\n".join(
        f"YT{i}: {x.get('title', '')[:110]} [{x.get('channel', '')}"
        + (f", {x['views']:,} views]" if x.get("views") else "]")
        for i, x in enumerate(yt_trends)
    ) or "None"
    hd_txt = "\n".join(
        f"H{i}: {h.get('title', '')[:120]} ({h.get('source', '')})"
        for i, h in enumerate(headlines)
    ) or "None"
    hn_txt = "\n".join(f"HN{i}: {x.get('title', '')[:110]}" for i, x in enumerate(hn)) or "None"
    return ig_txt, yt_txt, hd_txt, hn_txt


def build_script(history, signals):
    archetype = choose_archetype(history)
    log(f"   Archetype: {archetype[:70]}")

    fresh = filter_fresh_signals(signals, history)
    ig_trends = (fresh.get("instagram") or [])[:10]
    yt_trends = (fresh.get("youtube") or [])[:14]
    headlines = (fresh.get("headlines") or [])[:24]
    hn = (fresh.get("hn") or [])[:6]
    if not (ig_trends or yt_trends or headlines or hn):
        # If pre-filter dropped everything, fall back to full live feed so Gemini can still pick a fresh angle
        ig_trends = (signals.get("instagram") or [])[:10]
        yt_trends = (signals.get("youtube") or [])[:14]
        headlines = (signals.get("headlines") or [])[:24]
        hn = (signals.get("hn") or [])[:6]

    ig_txt, yt_txt, hd_txt, hn_txt = _format_compact_signals(ig_trends, yt_trends, headlines, hn)
    recent = history_digest(history)
    finale_note = (
        f"Scene {NUM_SCENES} (purpose='conclusion') is spoken FULLSCREEN directly by the host to camera: "
        "leave the viewer genuinely thinking with an unforgettable final realization/conclusion (NOT the main hook — put the biggest hook in Scene 1!)."
    )

    def make_prompt(rejected_list):
        reject_block = ""
        if rejected_list:
            reject_block = (
                "\n\nCRITICAL REJECTION NOTICE - PREVIOUS ATTEMPT(S) FAILED UNIQUENESS/QUALITY:\n"
                + "\n".join(f"- DO NOT USE: {r}" for r in rejected_list)
                + "\nPick a COMPLETELY DIFFERENT unused astronomy topic from the live feeds above! "
                "NO TOPICS FROM THIS LIST OR THE COVERED LIST BELOW!"
            )
        return f"""You are a viral Indian Gen-Z astronomy storyteller scripting a {NUM_SCENES}-scene vertical Short/Reel (28-36s total, 9:16 60fps).
DATE: {datetime.now(timezone.utc):%A, %d %B %Y}

1. TOPIC SELECTION (STRICT REAL ASTRONOMY / SPACE SCIENCE ONLY):
- Pick ONE mind-blowing, human-relatable astronomy/space story from the live feeds below (priority: [IG SPACE] or [YT SPACE] first, else [SPACE HEADLINES] / [HN SPACE]).
- Put exact ID ("IG0", "YT2", "H4", etc.) in "anchor". NEVER invent fake discoveries, UFO clickbait, or non-space topics.

2. MANDATORY CURIOSITY-CHAIN DIALOGUE FORMULA (NEVER SOUND LIKE A TEXTBOOK OR LECTURE!):
Write like a smart friend dropping a mind-blowing secret at 2 AM — talking directly to "तुम" (you).
NEVER dump theory first and save the interesting question for the end! Put the MOST intriguing question/doubt in SCENE 1!
Follow this EXACT beat-by-beat curiosity chain across the {NUM_SCENES} scenes:
- Scene 1 [hook]: Start with a simple, provocative assumption/false belief to shatter OR an everyday-relatable doubt/question people never thought of. Make them stop and think "wait, REALLY?!" in the first 2 seconds. (e.g., "तुम्हें लगता है बिजली सिर्फ ज़मीन पर गिरती है? गलत!" or "तुम अभी जिस सूरज को देख रहे हो, वो असली जगह पर है ही नहीं।")
- Scene 2 [context]: One short, punchy context drop that flips their assumption immediately (zero heavy jargon).
- Scene 3 [answer_q1]: Answer the first "क्यों / कैसे?" in the viewer's head — in a way that immediately sparks a NEW bigger question in their mind.
- Scene 4 [answer_q2]: Answer THAT new question with a wilder real twist — which opens an even deeper "फिर क्या होता है?" question.
- Scene 5 [answer_q3]: Answer that twist with real telescope/mission proof or an astonishing comparison — keeping curiosity rising.
- Scene 6 [connect]: Connect it directly to humans, Earth, or everyday life (making them ask "क्या हमारे साथ भी ऐसा हो सकता है?").
- Scene 7 [payoff]: Deliver the jaw-dropping real answer that ties the whole chain together.
- Scene {NUM_SCENES} [conclusion]: {finale_note}

BANNED TEXTBOOK OPENINGS (instant rejection): "Did you know", "Kya aap jaante hain", "Aaj hum baat karenge", "Scientists discovered...", "NASA found...", "Astronomers found...", "In space...", "Universe mein ek...".

3. STRICT SCRIPT SPLIT (MANDATORY FOR en-AU-WilliamMultilingualNeural):
- Every Hindi word MUST be pure Devanagari (तुम, तुम्हें, क्या, है, नहीं, लेकिन, सोचो)—ZERO Romanized Hindi ("hai", "kya", "mein", "aur", "nahi").
- Every English word, number, and science term MUST be Latin English (planet, lightning, black hole, gravity, NASA, JWST, 8 minutes).
- Keep every scene crisp (7-11 words per scene, ~62-84 words total -> natural 26-35s). Spell out units ("kilometers", "percent", "degrees Celsius"). End each scene with ।, ., or ?. No ellipses (...) or em-dashes (—).

4. STRICT SCREEN & VISUAL MATCHING:
- "on_screen_hook" (2-5 ALL-CAPS English words) must match Scene 1's bold curiosity hook.
- "caption_en" MUST directly mirror what is spoken in THAT exact scene (4-8 punchy English words).
- Every scene MUST have a DISTINCT, CONCRETE physical "subject" and "search_queries" matching THAT spoken line (concrete space objects/phenomena so NASA Video Library & Pixabay find exact matches; NEVER abstract hype words like "viral", "mystery", "shocking").
- Prefer "media": "video" (real space videos from NASA & Pixabay); use "image" only where crisp astronomy photography shines.

[IG SPACE]:
{ig_txt[:1800]}

[YT SPACE]:
{yt_txt[:2200]}

[SPACE HEADLINES]:
{hd_txt[:3200]}

[HN SPACE]:
{hn_txt[:700]}

[NO TOPICS FROM THIS LIST - ALREADY COVERED, NEVER REPEAT ANY OF THESE]:
{recent}
{reject_block}

[STORY ANGLE]: {archetype}

Return ONLY valid JSON with exactly {NUM_SCENES} scenes:
{{
  "topic_title": "specific English title",
  "core_subject_slug": "lowercase-hyphenated-topic-id",
  "canonical_subject": "specific named object or phenomenon in English",
  "phenomenon": "one-line physical mechanism",
  "key_entities": ["named objects"],
  "angle": "the core curiosity twist that hooks everyday viewers",
  "anchor": "IG0 or YT0 or H0",
  "score": 9.2,
  "key_facts": ["3-5 verified facts"],
  "sources": ["source URL if available"],
  "on_screen_hook": "2-5 POWERFUL ENGLISH WORDS",
  "instagram_caption": "Roman-script Gen-Z Hinglish hook + curiosity twist + comment-bait question + 5 space hashtags",
  "scenes": [{{
    "narration": "conversational Devanagari Hindi + Latin English science terms (7-11 words)",
    "caption_en": "punchy English translation matching this exact spoken line (4-8 words)",
    "purpose": "hook / context / answer_q1 / answer_q2 / answer_q3 / connect / payoff / conclusion",
    "subject": "concrete physical visual subject for THIS scene in English",
    "visual_concept": "real space footage/photo matching THIS spoken line",
    "visual_keywords": ["3-5 concrete English space keywords"],
    "search_queries": ["2-3 concrete English queries for NASA Video Library & Pixabay"],
    "media": "video"
  }}]
}}"""

    rejected = []
    last_err = ""
    for attempt in range(MAX_TOPIC_RETRIES):
        try:
            raw = call_gemini_json(make_prompt(rejected))
            clean, errors = check_script(raw)
            if errors:
                raise ValueError("storyboard error: " + "; ".join(errors[:4]))

            # 1. Confirm strictly astronomy/space topic
            topic_blob = " ".join([
                clean["topic_title"], clean["canonical_subject"], clean["phenomenon"],
                " ".join(clean.get("key_entities") or []),
            ])
            if not is_valid_space_signal(topic_blob):
                msg = f"'{clean['topic_title']}' (not pure astronomy/space science)"
                log(f"[Scout] Rejected non-astronomy candidate {msg}; retrying ({attempt + 1}/{MAX_TOPIC_RETRIES})...")
                rejected.append(msg)
                continue

            # 2. Confirm anti-cliche hook on Scene 1
            s1_narr = clean["scenes"][0]["narration"].strip()
            s1_cap = clean["scenes"][0]["caption_en"].strip()
            if _CLICHE_HOOK_RX.search(s1_narr) or _CLICHE_HOOK_RX.search(s1_cap):
                msg = f"'{clean['topic_title']}' (generic cliche opening '{s1_cap[:40]}')"
                log(f"[Scout] Rejected cliche hook {msg}; retrying ({attempt + 1}/{MAX_TOPIC_RETRIES})...")
                rejected.append(msg)
                continue

            headline_anchor = str(raw.get("anchor") or "")
            src = list(clean.get("sources") or [])
            m_ig = re.search(r"IG(\d+)", headline_anchor)
            m_yt = re.search(r"YT(\d+)", headline_anchor)
            m_h = re.search(r"H(\d+)", headline_anchor)
            m_hn = re.search(r"HN(\d+)", headline_anchor)
            if m_ig and 0 <= int(m_ig.group(1)) < len(ig_trends):
                idx = int(m_ig.group(1))
                if ig_trends[idx].get("permalink"):
                    src.append(ig_trends[idx]["permalink"])
                headline_anchor = f"IG{idx}: {ig_trends[idx]['hook_caption'][:70]}"
            elif m_yt and 0 <= int(m_yt.group(1)) < len(yt_trends):
                idx = int(m_yt.group(1))
                if yt_trends[idx].get("url"):
                    src.append(yt_trends[idx]["url"])
                headline_anchor = f"YT{idx}: {yt_trends[idx]['title']}"
            elif m_h and 0 <= int(m_h.group(1)) < len(headlines):
                idx = int(m_h.group(1))
                if headlines[idx].get("link"):
                    src.append(headlines[idx]["link"])
                headline_anchor = f"H{idx}: {headlines[idx]['title']}"
            elif m_hn and 0 <= int(m_hn.group(1)) < len(hn):
                idx = int(m_hn.group(1))
                if hn[idx].get("link"):
                    src.append(hn[idx]["link"])
                headline_anchor = f"HN{idx}: {hn[idx]['title']}"
            clean["sources"] = list(dict.fromkeys(src))[:8]

            concept = {
                "title": clean["topic_title"],
                "core_subject_slug": clean["core_subject_slug"],
                "canonical_subject": clean["canonical_subject"],
                "phenomenon": clean["phenomenon"],
                "key_entities": clean.get("key_entities", []),
                "angle": clean.get("angle", ""),
                "anchor": headline_anchor or "trending",
                "key_facts": raw.get("key_facts", []),
                "source_urls": clean.get("sources", []),
                "score": float(raw.get("score", 8.8) or 8.8),
            }

            # 3. Confirm uniqueness BEFORE any TTS, media download, or rendering!
            dup = find_duplicate(clean, history) or find_duplicate(concept, history)
            if dup:
                msg = f"'{clean['topic_title']}' (clashes with: {dup})"
                log(f"[Scout] Rejected duplicate {msg}; retrying ({attempt + 1}/{MAX_TOPIC_RETRIES})...")
                rejected.append(msg)
                continue

            log(f"[Scout] Confirmed unique topic: {clean['topic_title']} | anchor={concept['anchor'][:60]}")
            return clean, concept, archetype
        except Exception as e:
            last_err = redact(e)[:180]
            log(f"[Script] Gemini attempt {attempt + 1}/{MAX_TOPIC_RETRIES} failed ({last_err})")
            if GEMINI_EXHAUSTED:
                break

    raise RuntimeError(
        f"Could not secure a unique, valid live astronomy topic after {MAX_TOPIC_RETRIES} attempt(s) "
        f"(rejected={len(rejected)}, last_err={last_err or 'duplicates'}). Refusing to use stale hardcoded fallback."
    )


# ==========================================================================================
# 6. VOICE: PER-SCENE EDGE-TTS -> TRIM -> GAP CHECK -> SAMPLE-EXACT CONCAT
# ==========================================================================================
def run_cmd(cmd, timeout=600, what="ffmpeg"):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", "replace")[-900:]
        raise RuntimeError(f"{what} failed (exit {p.returncode}): {redact(tail)}")
    return p


def get_audio_duration(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        timeout=30,
    )
    return float(out.decode().strip())


def detect_silences(path, noise_db, min_dur):
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af",
        f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-",
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode != 0:
        raise RuntimeError(f"silencedetect failed: {err[-400:]}")
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    dur = None
    out = []
    for i, s in enumerate(starts):
        if i < len(ends):
            e = ends[i]
        else:
            if dur is None:
                dur = get_audio_duration(path)
            e = dur
        out.append((max(0.0, s), e))
    return out


def wav_read_mono16(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{path}: expected mono 16-bit wav")
        sr = w.getframerate()
        data = array.array("h")
        data.frombytes(w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        data.byteswap()
    return data, sr


def wav_write_mono16(path, data, sr=SR):
    d = array.array("h", data)
    if sys.byteorder == "big":
        d.byteswap()
    tmp = path + ".tmp.wav"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(d.tobytes())
    os.replace(tmp, path)


def rms_db(samples):
    if not samples:
        return -120.0
    acc = sum(v * v for v in samples)
    rms = math.sqrt(acc / len(samples))
    return 20 * math.log10(rms / 32768.0) if rms > 0 else -120.0


def _apply_fades(data, n=240):
    n = min(n, len(data) // 4)
    for i in range(n):
        g = i / n
        data[i] = int(data[i] * g)
        data[-1 - i] = int(data[-1 - i] * g)
    return data


def process_tts_segment(raw_path, out_wav):
    tmp = out_wav + ".dec.wav"
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", raw_path,
         "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", tmp],
        timeout=120,
    )
    data, sr = wav_read_mono16(tmp)
    total = len(data) / sr
    if total < 0.25:
        os.remove(tmp)
        raise ValueError(f"empty/too-short TTS audio ({total:.2f}s)")
    sil = detect_silences(tmp, SEG_SILENCE_DB, 0.05)
    lead_end, trail_start = 0.0, total
    for s, e in sil:
        if s <= 0.02:
            lead_end = max(lead_end, e)
        if e >= total - 0.02:
            trail_start = min(trail_start, s)
    a = max(0.0, lead_end - 0.03)
    b = min(total, trail_start + 0.08)
    if b - a < 0.3:
        os.remove(tmp)
        raise ValueError("TTS segment is (almost) entirely silent")
    internal = [
        (s, e) for s, e in sil
        if s > lead_end + 0.01 and e < trail_start - 0.01 and e - s > MAX_INTERNAL_SILENCE
    ]
    if internal:
        os.remove(tmp)
        raise ValueError("long internal silence " + ", ".join(f"{s:.2f}-{e:.2f}s" for s, e in internal))
    seg = array.array("h", data[int(a * sr):int(b * sr)])
    peak = max(abs(min(seg)), abs(max(seg))) if seg else 0
    clipped = sum(1 for v in seg if v >= 32760 or v <= -32760)
    if peak < 300:
        os.remove(tmp)
        raise ValueError("TTS segment level is near digital silence")
    if clipped > 0.01 * len(seg):
        os.remove(tmp)
        raise ValueError("TTS segment is heavily clipped")
    wav_write_mono16(out_wav, _apply_fades(seg), sr)
    os.remove(tmp)
    return len(seg) / sr, {"trimmed_lead": round(a, 3), "trimmed_tail": round(total - b, 3), "raw": round(total, 3)}


async def _edge_tts_save(text, voice, rate, pitch, path):
    import edge_tts
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await asyncio.wait_for(comm.save(path), timeout=90)


def edge_tts_engine(text, voice, out_path, rate=None):
    asyncio.run(_edge_tts_save(text, voice, rate or TTS_RATE, TTS_PITCH, out_path))


def _voice_ok_for_hindi(v):
    name = v.get("ShortName", "")
    return name.startswith("hi-IN-") or "Multilingual" in name


def resolve_voices():
    """Always puts DEFAULT_VOICE (en-AU-WilliamMultilingualNeural) first, followed by multilingual/Hindi backups."""
    wanted = [VOICE] + [v for v in VOICE_FALLBACKS if v != VOICE]
    if TTS_ENGINE is not None:
        return wanted
    try:
        import edge_tts
        voices = asyncio.run(asyncio.wait_for(edge_tts.list_voices(), timeout=40))
    except ImportError:
        raise RuntimeError("edge-tts is not installed (pip install edge-tts).")
    except Exception as e:
        log(f"[Voice] Could not list voices ({redact(e)[:100]}); using {DEFAULT_VOICE} directly.")
        return list(dict.fromkeys([DEFAULT_VOICE] + wanted))

    by_name = {v.get("ShortName"): v for v in voices}
    order = []
    for v in wanted:
        info = by_name.get(v)
        if not info:
            warn(f"Voice '{v}' is not listed by Edge TTS right now.")
            continue
        if not _voice_ok_for_hindi(info):
            warn(f"Voice '{v}' ({info.get('Locale')}) is not multilingual/Hindi; skipping.")
            continue
        order.append(v)

    multi_male = sorted([n for n, i in by_name.items() if "Multilingual" in n and i.get("Gender") == "Male"])
    hindi_male = sorted([n for n, i in by_name.items() if n.startswith("hi-IN-") and i.get("Gender") == "Male"])
    for v in multi_male + hindi_male:
        if v not in order:
            order.append(v)

    if not order:
        order = [DEFAULT_VOICE]
    log(f"[Voice] Voice order: {', '.join(order[:4])}")
    return order


def synthesize_scene_audio(scenes, voices, workdir=TEMP_DIR, rate=None):
    """
    Synthesizes each scene separately with resilient retries (up to 4 attempts with progressive backoff
    so transient Edge-TTS websocket close 1006 drops never kick us off en-AU-WilliamMultilingualNeural).
    """
    os.makedirs(workdir, exist_ok=True)
    engine = TTS_ENGINE or (lambda text, voice, path: edge_tts_engine(text, voice, path, rate))
    last_err = ""

    for voice in voices:
        seg_paths, infos, ok = [], [], True
        for s in scenes:
            i = s["index"]
            raw = os.path.join(workdir, f"tts_{i}.mp3")
            out = os.path.join(workdir, f"tts_{i}.wav")
            cleaned_alt = re.sub(r"[,;:!?]", " ", s["spoken"]).strip()
            text_variants = [s["spoken"], s["spoken"], cleaned_alt, cleaned_alt]
            backoffs = [1.5, 3.0, 5.0, 0.0]
            done = False

            for attempt, (text, wait_s) in enumerate(zip(text_variants, backoffs)):
                try:
                    if os.path.exists(raw):
                        os.remove(raw)
                    engine(text, voice, raw)
                    if not os.path.exists(raw) or os.path.getsize(raw) < 500:
                        raise ValueError("TTS produced no audio file")
                    dur, info = process_tts_segment(raw, out)
                    if dur < 0.30 * s["estimated_seconds"]:
                        raise ValueError(f"TTS audio too short ({dur:.2f}s vs ~{s['estimated_seconds']}s)")
                    info.update({"scene": i + 1, "seconds": round(dur, 3), "attempt": attempt + 1})
                    infos.append(info)
                    seg_paths.append(out)
                    done = True
                    break
                except Exception as e:
                    last_err = f"scene {i + 1} / {voice}: {e}"
                    log(f"[Voice] {last_err} (attempt {attempt + 1}/4)")
                    if wait_s > 0:
                        time.sleep(wait_s)

            if not done:
                ok = False
                break

        if not ok:
            warn(f"Voice {voice} failed after retries ({last_err[:120]}); trying next voice.")
            continue

        gap = array.array("h", bytes(2 * int(round(SCENE_GAP * SR))))
        full = array.array("h")
        spans = []
        for k, pth in enumerate(seg_paths):
            data, _ = wav_read_mono16(pth)
            st = len(full) / SR
            full.extend(data)
            spans.append((st, len(full) / SR))
            if k < len(seg_paths) - 1:
                full.extend(gap)
        out = os.path.join(workdir, "voice_full.wav")
        wav_write_mono16(out, full)
        log(f"[Voice] {voice}: {len(full) / SR:.2f}s narration, {len(spans)} scenes, gap {SCENE_GAP:.2f}s")
        return out, spans, voice, infos

    raise RuntimeError(f"Narration could not be synthesised cleanly with any voice ({last_err[:200]}).")


def fit_narration_duration(voice_wav, spans, workdir=TEMP_DIR):
    """
    Keeps total reel duration strictly within [20.0, 40.0] seconds WITHOUT distorting voice pitch/speed.
    First adjusts inter-scene gaps/tail naturally if slightly short; only applies gentle atempo within
    [0.85, 1.18] if still needed.
    """
    global TAIL_SECONDS
    current_speech = float(spans[-1][1])
    current_total = current_speech + TAIL_SECONDS
    safe_min_total, safe_max_total = 20.6, 39.4
    if safe_min_total <= current_total <= safe_max_total:
        return voice_wav, spans, 1.0

    # If slightly short, first add natural breathing room between scenes (up to 0.38s gap) & tail (up to 1.0s)
    if current_total < safe_min_total and len(spans) > 1:
        data, _ = wav_read_mono16(voice_wav)
        extra_gap = min(0.22, (safe_min_total - current_total) / (len(spans) - 1))
        if extra_gap > 0.01:
            pad_samples = array.array("h", bytes(2 * int(round(extra_gap * SR))))
            rebuilt = array.array("h")
            new_spans = []
            for idx, (a, b) in enumerate(spans):
                seg = data[int(round(a * SR)):int(round(b * SR))]
                st = len(rebuilt) / SR
                rebuilt.extend(seg)
                new_spans.append((st, len(rebuilt) / SR))
                if idx < len(spans) - 1:
                    rebuilt.extend(pad_samples)
            voice_wav = os.path.join(workdir, "voice_padded.wav")
            wav_write_mono16(voice_wav, rebuilt)
            spans = new_spans
            current_speech = float(spans[-1][1])
            current_total = current_speech + TAIL_SECONDS
        if current_total < safe_min_total:
            TAIL_SECONDS = min(1.0, TAIL_SECONDS + (safe_min_total - current_total))
            current_total = current_speech + TAIL_SECONDS
        if safe_min_total <= current_total <= safe_max_total:
            log(f"[Voice] Natural pause adjustment -> {current_total:.2f}s (1.00x voice speed preserved)")
            return voice_wav, spans, 1.0

    target_speech = (safe_min_total if current_total < safe_min_total else safe_max_total) - TAIL_SECONDS
    scale = max(0.84, min(1.18, target_speech / max(0.01, current_speech)))
    tempo = 1.0 / scale

    out = os.path.join(workdir, "voice_fitted.wav")
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", voice_wav,
         "-filter:a", f"atempo={tempo:.8f},aresample={SR}", "-ac", "1", "-ar", str(SR),
         "-c:a", "pcm_s16le", out],
        timeout=180,
        what="voice duration fit",
    )
    actual = get_audio_duration(out)
    actual_scale = actual / max(0.01, current_speech)
    adjusted = [(a * actual_scale, b * actual_scale) for a, b in spans]
    fitted_total = adjusted[-1][1] + TAIL_SECONDS
    if not (20.0 <= fitted_total <= 40.0):
        raise RuntimeError(f"Narration duration {fitted_total:.2f}s is outside the required 20-40s window")
    log(f"[Voice] Gentle natural fit {current_total:.2f}s -> {fitted_total:.2f}s (tempo {tempo:.2f}x)")
    return out, adjusted, actual_scale


def check_scene_levels(voice_wav, spans):
    data, sr = wav_read_mono16(voice_wav)
    levels = [rms_db(data[int(a * sr):int(b * sr)]) for a, b in spans]
    med = sorted(levels)[len(levels) // 2]
    bad = [(i + 1, round(l, 1)) for i, l in enumerate(levels) if l < med - SCENE_LEVEL_SPREAD_DB]
    return levels, bad


def build_timeline(spans, tail=None):
    tail = TAIL_SECONDS if tail is None else tail
    n = len(spans)
    total = spans[-1][1] + tail
    cuts = [0.0]
    for i in range(1, n):
        actual_gap = max(0.0, spans[i][0] - spans[i - 1][1])
        lead = min(actual_gap / 2.0, 0.12)
        cuts.append(max(cuts[-1] + 0.1, spans[i][0] - lead))
    cuts.append(total)
    frame_cuts = [int(round(c * FPS)) for c in cuts]
    frames = [frame_cuts[i + 1] - frame_cuts[i] for i in range(n)]
    if any(f < 6 for f in frames):
        raise RuntimeError(f"A scene is shorter than 0.2s ({frames}); narration timing is broken.")
    total_frames = frame_cuts[-1]
    return {
        "cuts": [round(c, 4) for c in cuts],
        "frames": frames,
        "total_frames": total_frames,
        "total": total_frames / FPS,
        "speech": [(round(a, 4), round(b, 4)) for a, b in spans],
    }


# ==========================================================================================
# 7. AUDIO MIX & QUALITY ASSURANCE
# ==========================================================================================
def pick_music():
    files = []
    for d in ("music", "assets"):
        if os.path.isdir(d):
            files += sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".mp3", ".m4a", ".wav")))
    if not files and os.path.exists("bg_music.mp3"):
        files = ["bg_music.mp3"]
    return rotated(files)[0] if files else None


def measure_loudness(path):
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af",
         "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    err = p.stderr.decode("utf-8", "replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S)
    if p.returncode != 0 or not m:
        raise RuntimeError("loudness measurement failed")
    return json.loads(m.group(0))


def fit_wav_length(path, n_samples):
    with wave.open(path, "rb") as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    fs = params.nchannels * params.sampwidth
    have = len(frames) // fs
    if have == n_samples:
        return have
    frames = frames[:n_samples * fs] if have > n_samples else frames + bytes(fs * (n_samples - have))
    tmp = path + ".fit.wav"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(params.sampwidth)
        w.setframerate(params.framerate)
        w.writeframes(frames)
    os.replace(tmp, path)
    return have


def compute_lipsync_states(voice_wav, timeline, fps=FPS):
    """
    Drives host mouth state (0=closed/still, 1=open/speaking) directly from the fitted voice_wav
    RMS amplitude envelope sampled every ~83ms (5 frames @ 60fps).
    Strictly locked CLOSED (0) during every silence, pause, inter-scene gap, and end tail.
    """
    total_frames = int(timeline["total_frames"])
    data, sr = wav_read_mono16(voice_wav)
    step = max(1, int(round(fps * 0.083333)))  # 5 frames @ 60fps (~83.3ms), 3 frames @ 30fps (100ms)
    n_win = max(1, math.ceil(total_frames / step))
    speech_spans = timeline.get("speech") or []

    win_dbs = []
    win_in_speech = []
    for k in range(n_win):
        t0 = (k * step) / fps
        t1 = min(total_frames, (k + 1) * step) / fps
        mid = 0.5 * (t0 + t1)
        in_sp = any((a - 0.02) <= mid <= (b + 0.02) for a, b in speech_spans) if speech_spans else True
        s0 = max(0, min(len(data), int(round(t0 * sr))))
        s1 = max(s0, min(len(data), int(round(t1 * sr))))
        db = rms_db(data[s0:s1]) if s1 > s0 else -120.0
        win_dbs.append(db)
        win_in_speech.append(in_sp)

    active = [db for db, sp in zip(win_dbs, win_in_speech) if sp and db > -44.0]
    if not active:
        return [0] * total_frames

    active_sorted = sorted(active)
    speech_med = active_sorted[len(active_sorted) // 2]
    # Anything below this threshold is strictly treated as silence/pause -> mouth closed & still
    silence_thresh = max(-40.0, speech_med - 18.0)

    win_states = []
    open_streak = 0
    for k, (db, sp) in enumerate(zip(win_dbs, win_in_speech)):
        if (not sp) or (db < silence_thresh):
            win_states.append(0)
            open_streak = 0
            continue
        # Local 5-window (~415ms) speech energy reference for natural syllable open/close rhythm
        lo, hi = max(0, k - 2), min(n_win, k + 3)
        local_vals = [win_dbs[j] for j in range(lo, hi) if win_in_speech[j] and win_dbs[j] >= silence_thresh]
        local_avg = sum(local_vals) / len(local_vals) if local_vals else speech_med

        if open_streak >= 3:
            # Cap continuous open at ~250ms so multi-syllable speech looks naturally articulated
            st = 0
        elif db >= local_avg - 2.2:
            st = 1
        elif db < local_avg - 5.0:
            st = 0
        else:
            st = 1 if open_streak == 0 else 0

        win_states.append(st)
        open_streak = (open_streak + 1) if st == 1 else 0

    # Expand window states to exact frame-level array of length total_frames
    frame_states = []
    for k, st in enumerate(win_states):
        count = min(step, total_frames - len(frame_states))
        if count <= 0:
            break
        frame_states.extend([st] * count)
    while len(frame_states) < total_frames:
        frame_states.append(0)
    return frame_states[:total_frames]


def states_to_runs(frame_states, start_frame=0, end_frame=None):
    """Run-length encodes frame_states[start_frame:end_frame] into [(state, frame_count), ...]."""
    sl = frame_states[start_frame:end_frame]
    if not sl:
        return [(0, 1)]
    runs = []
    cur, cnt = sl[0], 1
    for st in sl[1:]:
        if st == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur, cnt = st, 1
    runs.append((cur, cnt))
    return runs


def make_whoosh_sfx(out_wav):
    """Synthesizes a clean subtle cinematic air-whoosh SFX (zero external assets required)."""
    fc = (
        "anoisesrc=d=0.26:c=pink:r=48000:a=0.18,"
        "bandpass=f=480:width_type=h:w=650,"
        "afade=t=in:st=0:d=0.09,afade=t=out:st=0.11:d=0.15,"
        "volume=0.22,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    )
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", fc,
         "-c:a", "pcm_s16le", "-ar", "48000", out_wav],
        timeout=60,
        what="whoosh sfx",
    )
    return out_wav


def mix_audio(voice_wav, total, out_wav, music=None, sfx_times=None):
    m = measure_loudness(voice_wav)
    n_total = int(round(total * SR))
    vchain = (
        "highpass=f=70,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
        "linear=true,aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    )
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", voice_wav]
    fc_parts = []
    mix_inputs = []
    next_in = 1

    if music and MUSIC_VOLUME > 0:
        try:
            mdur = get_audio_duration(music)
        except Exception:
            mdur = 0.0
        span = int(max(0.0, mdur - 2.0))
        seed = (int(hashlib.md5(os.path.basename(music).encode()).hexdigest(), 16) % span) if span > 1 else 0
        cmd.extend(["-ss", str(seed), "-stream_loop", "-1", "-i", music])
        fc_parts.append(f"[0:a]{vchain},asplit=2[vk][vm]")
        fc_parts.append(
            f"[{next_in}:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"volume={MUSIC_VOLUME:.3f},afade=t=in:d=0.6[m0]"
        )
        fc_parts.append("[m0][vk]sidechaincompress=threshold=0.05:ratio=4:attack=25:release=400:makeup=1[md]")
        mix_inputs.extend(["[vm]", "[md]"])
        next_in += 1
    else:
        fc_parts.append(f"[0:a]{vchain}[vm]")
        mix_inputs.append("[vm]")

    # Optional subtle transition whoosh accents (at hook, mid-rehook, and finale transition)
    valid_sfx = [round(t, 3) for t in (sfx_times or []) if 0.0 <= t < total - 0.35][:4]
    if valid_sfx:
        whoosh_wav = os.path.join(os.path.dirname(out_wav) or TEMP_DIR, "whoosh_sfx.wav")
        try:
            make_whoosh_sfx(whoosh_wav)
            cmd.extend(["-i", whoosh_wav])
            sfx_idx = next_in
            if len(valid_sfx) == 1:
                ms = int(round(valid_sfx[0] * 1000))
                fc_parts.append(f"[{sfx_idx}:a]adelay={ms}|{ms}[sfx_all]")
            else:
                split_labels = "".join(f"[sx{k}]" for k in range(len(valid_sfx)))
                fc_parts.append(f"[{sfx_idx}:a]asplit={len(valid_sfx)}{split_labels}")
                delayed = []
                for k, t_sfx in enumerate(valid_sfx):
                    ms = int(round(t_sfx * 1000))
                    fc_parts.append(f"[sx{k}]adelay={ms}|{ms}[sxd{k}]")
                    delayed.append(f"[sxd{k}]")
                fc_parts.append(f"{''.join(delayed)}amix=inputs={len(valid_sfx)}:duration=longest:normalize=0[sfx_all]")
            mix_inputs.append("[sfx_all]")
        except Exception as e:
            log(f"[AudioMix] SFX skipped: {redact(e)[:80]}")

    if len(mix_inputs) > 1:
        fc_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0:dropout_transition=0,"
            f"alimiter=limit=0.95:level=false,apad=whole_len={n_total},atrim=end_sample={n_total}[a]"
        )
    else:
        fc_parts.append(
            f"{mix_inputs[0]}alimiter=limit=0.95:level=false,apad=whole_len={n_total},atrim=end_sample={n_total}[a]"
        )

    cmd.extend(["-filter_complex", ";".join(fc_parts), "-map", "[a]", "-c:a", "pcm_s16le", "-ar", "48000", out_wav])
    run_cmd(cmd, timeout=300, what="audio mix")
    fit_wav_length(out_wav, n_total)
    d = get_audio_duration(out_wav)
    log(f"[AudioMix] measured={d:.3f}s expected={total:.3f}s diff={d - total:+.3f}s")
    if abs(d - total) > 0.25:
        raise RuntimeError(f"Mixed audio is {d:.3f}s, expected {total:.3f}s")
    return out_wav


def audio_gaps_in_narration(path, speech_start, speech_end):
    problems = []
    for db, mx, label in ((FINAL_MUTE_DB, FINAL_MUTE_MAX, "mute"), (FINAL_QUIET_DB, FINAL_QUIET_MAX, "very quiet")):
        for s, e in detect_silences(path, db, mx):
            s2, e2 = max(s, speech_start), min(e, speech_end)
            if e2 - s2 >= mx - 1e-3:
                problems.append(f"{label} {s2:.2f}-{e2:.2f}s ({e2 - s2:.2f}s at {db} dB)")
    return problems


# ==========================================================================================
# 8. ON-SCREEN CAPTIONS (ASS, 720x1280)
# ==========================================================================================
def _ass_time(t):
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text):
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def _wrap(text, width, max_lines=2):
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\\N".join(lines[:max_lines])


def caption_chunks(caption, max_words=4, max_chars=24):
    words = caption.split()
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or len(" ".join(cur + [w])) > max_chars):
            chunks.append(" ".join(cur))
            cur = []
        cur.append(w)
    if cur:
        chunks.append(" ".join(cur))
    if len(chunks) >= 2 and len(chunks[-1].split()) == 1 and len(chunks[-2]) + len(chunks[-1]) < 28:
        last = chunks.pop()
        chunks[-1] = chunks[-1] + " " + last
    return chunks


def _highlight_phrase(words, active_idx):
    """Formats a 2-4 word caption phrase with the active word popped in cosmic gold."""
    parts = []
    for j, w in enumerate(words):
        ew = _ass_escape(w)
        if j == active_idx:
            parts.append(f"{{\\c&H0038D9FF&}}{ew}{{\\c&H00FFFFFF&}}")
        else:
            parts.append(ew)
    return " ".join(parts)


def build_ass(scenes, timeline, hook_text, path="captions.ass", has_host_pip=False):
    # Virtual PlayRes 720x1280 scales vector fonts identically on both 1080x1920 and 720x1280!
    hook_margin_v = 345 if has_host_pip else 185
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,DejaVu Sans,50,&H00FFFFFF,&H0038D9FF,&H00000000,&H90000000,-1,0,0,0,100,100,0.5,0,1,4.5,2,2,42,42,295,1
Style: Hook,DejaVu Sans,58,&H0038D9FF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,5.5,2.5,8,42,42,""" + str(hook_margin_v) + """,1
Style: Brand,DejaVu Sans,24,&H55FFFFFF,&H55FFFFFF,&H70000000,&H00000000,-1,0,0,0,100,100,0.5,0,1,2,0,7,30,30,130,1
Style: Label,DejaVu Sans,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,1,0,1,3,1,5,40,40,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hook = screen_text(hook_text, "SPACE DISCOVERY")
    brand = screen_text(CHANNEL_HANDLE.replace("@", ""), "AETHER ORIGIN")
    lines = [
        # Subtle channel watermark in top-left safe zone (symmetrical with top-right Host PiP)
        f"Dialogue: 1,{_ass_time(0)},{_ass_time(timeline['total'])},Brand,,0,0,0,,"
        f"{{\\fad(200,300)}}@{_ass_escape(brand.lower())}",
        # Scroll-stopping cosmic gold Hook Banner (0 - 2.4s) with punchy scale pop-in
        f"Dialogue: 3,{_ass_time(0)},{_ass_time(min(2.4, timeline['total']))},Hook,,0,0,0,,"
        f"{{\\fscx88\\fscy88\\t(0,110,\\fscx103\\fscy103)\\t(110,180,\\fscx100\\fscy100)\\fad(60,240)}}{_wrap(_ass_escape(hook), 16)}",
    ]
    speech = timeline["speech"]
    cuts = timeline["cuts"]
    for s in scenes:
        i = s["index"]
        cap = screen_text(s["caption_en"], s.get("subject", "SPACE FACT"))
        a, b = speech[i]
        b = max(b, a + 0.5)
        end_limit = cuts[i + 1]
        chunks = caption_chunks(cap)
        # Weight chunks by character + word count so timing closely tracks spoken cadence
        c_weights = [sum(max(2, len(w)) for w in c.split()) for c in chunks]
        tot_cw = max(1, sum(c_weights))
        t = a
        for ci, (c, cw) in enumerate(zip(chunks, c_weights)):
            c_span = (b - a) * cw / tot_cw
            c_end = min(end_limit, t + c_span + (0.08 if ci == len(chunks) - 1 else 0.0))
            words = c.split()
            w_weights = [max(2, len(w)) for w in words]
            tot_ww = max(1, sum(w_weights))
            wt = t
            for wi, ww in enumerate(w_weights):
                w_span = (c_end - t) * ww / tot_ww
                wst = wt
                wen = c_end if wi == len(words) - 1 else min(c_end, wt + w_span)
                wt += w_span
                if wen <= wst + 0.03:
                    continue
                pop = "\\fscx94\\fscy94\\t(0,65,\\fscx100\\fscy100)" if wi == 0 else ""
                body = _highlight_phrase(words, wi)
                lines.append(
                    f"Dialogue: 2,{_ass_time(wst)},{_ass_time(wen)},Cap,,0,0,0,,"
                    f"{{{pop}}}{body}"
                )
            t += c_span
        if s.get("render_kind") == "diagram":
            labels = [screen_text(x, s.get("subject", "SPACE FACT")) for x in s["diagram"]["labels"]]
            labels = [x for x in labels if x]
            st, en = cuts[i], cuts[i + 1]
            y0 = 1280 * 0.535
            if labels:
                lines.append(
                    f"Dialogue: 1,{_ass_time(st)},{_ass_time(en)},Label,,0,0,0,,"
                    f"{{\\pos({720 / 2:.0f},{y0:.0f})\\fad(150,100)}}{_wrap(_ass_escape(labels[0]), 18)}"
                )
    text = header + "\n".join(lines) + "\n"
    validate_visible_text(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def validate_visible_text(ass_text):
    for ln in ass_text.splitlines():
        if ln.startswith("Dialogue:"):
            txt = ln.split(",", 9)[-1]
            if _DEVANAGARI.search(txt) or any(ord(ch) > 126 for ch in txt):
                raise ValueError(f"Non-ASCII text would be burned into video: {txt[:60]!r}")
    return True


# ==========================================================================================
# 9. REAL SPACE VISUALS (NASA + Pixabay + Pexels, 4-tier progressive matching)
# ==========================================================================================
OFFTOPIC = re.compile(
    r"\b(office|business|businessman|businesswoman|meeting|press|conference|briefing|interview|podium|speech|"
    r"ceremony|town hall|panel|webcast|remarks|q&a|reception|city|cities|street|traffic|car|cars|road|highway|"
    r"building|skyscraper|downtown|urban|people|person|man|woman|girl|boy|crowd|portrait|selfie|laptop|keyboard|"
    r"desk|employee|worker|team|logo|poster|patch|banner|typography|cartoon|game|toy|fireworks|concert|party|"
    r"wedding|food|fashion|advertis\w*|money|finance|stock|shopping|smartphone|phone|classroom|student|lecture|"
    r"podcast|award|handshake|signing|exhibit|museum|visitor|tour|subscribe|intro|outro|watermark|hud|countdown|"
    r"hourglass|stopwatch|neon text|infographic|template|slideshow)\b",
    re.I,
)
LAUNCH_RX = re.compile(r"\b(launch|liftoff|lift-off|rocket|countdown|launchpad|booster)\b", re.I)
VIDEO_GOOD = re.compile(
    r"(animation|visuali[sz]ation|simulation|flyby|fly-through|time.?lapse|footage|telescope|"
    r"hubble|webb|orbiter|spacecraft|rover|probe|observatory|image|mosaic|nebula|galaxy|cosmos)",
    re.I,
)


def _q(h):
    return urllib.parse.quote(h, safe=":/%~?&=+")


def probe_media(path):
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height:format=duration", "-of", "json", path],
            timeout=30,
        )
        info = json.loads(out)
        st = (info.get("streams") or [None])[0]
        if not st:
            return None
        raw = info.get("format", {}).get("duration")
        dur = float(raw) if raw not in (None, "N/A") else 0.0
        kind = "image" if st.get("codec_name") in {"mjpeg", "png", "webp", "bmp", "tiff"} else "video"
        return {"kind": kind, "duration": dur, "width": int(st.get("width", 0)), "height": int(st.get("height", 0))}
    except Exception:
        return None


def download_file(url, path, max_mb):
    url = clean_url(url)
    try:
        try:
            h = HTTP.head(url, timeout=12, allow_redirects=True)
            size = int(h.headers.get("Content-Length", 0) or 0)
            if size and size > max_mb * 1024 * 1024:
                return False
        except Exception:
            pass
        written = 0
        with HTTP.get(url, stream=True, timeout=(10, 60)) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    written += len(chunk)
                    if written > max_mb * 1024 * 1024:
                        raise ValueError("file too large")
                    f.write(chunk)
        return written > 20_000
    except Exception as e:
        log(f"      download failed: {redact(e)[:120]}")
        if os.path.exists(path):
            os.remove(path)
        return False


def _wb(pattern):
    return re.compile(r"(?<![a-z0-9])(?:" + pattern + r")(?:s|es)?(?![a-z0-9])", re.I)


_STOCK_RAW = [
    ("supernova", r"supernovae?|kilonova|nova|explosion|explode[sd]?|exploding|stellar death|dying star|remnant|blast|shock ?wave",
     ["supernova", "star explosion", "nebula"], r"supernovae?|nova|explosion|explode[sd]?|nebula|remnant|stellar|blast"),
    ("black hole", r"black hole|blackhole|event horizon|accretion|singularity|quasar|spaghettification|sagittarius a|m87|ton 618",
     ["black hole", "accretion disk", "quasar"], r"black hole|blackhole|accretion|event horizon|singularity|quasar|wormhole"),
    ("compact star", r"neutron star|pulsar|magnetar|white dwarf|red giant|dwarf star|stellar remnant|stephenson",
     ["neutron star", "pulsar", "red giant star"], r"neutron|pulsar|magnetar|white dwarf|red giant|dwarf|stellar|star"),
    ("nebula", r"nebula|gas cloud|gas shell|circumstellar|dust cloud|interstellar|molecular cloud|protostar|star formation",
     ["nebula", "space gas cloud", "star formation"], r"nebulae?|stellar|star|cosmic|space|galaxy|supernova|universe"),
    ("galaxy", r"galax\w*|milky way|andromeda|cosmic web|void|bootes|supercluster|cluster|universe|big bang|dark matter|dark energy|light year|deep field",
     ["galaxy", "milky way galaxy", "deep space universe"], r"galax\w*|milky way|universe|cosmos|cosmic|nebula|spiral|andromeda|deep space"),
    ("sun", r"sun|solar|sunspot|corona|flare|cme|coronal|heliosphere|geomagnetic|sunlight|aditya",
     ["sun solar flare", "sun corona", "sun space"], r"sun|solar|sunspot|corona|flare|star|stellar"),
    ("moon", r"moon|lunar|regolith|artemis|chandrayaan|apollo|crater",
     ["moon surface", "lunar craters", "moon space"], r"moon|lunar|crater|regolith|artemis|apollo"),
    ("mars", r"mars|martian|olympus mons|valles|perseverance|curiosity rover|red planet",
     ["mars planet", "mars surface", "mars rover"], r"mars|martian|rover|red planet|olympus"),
    ("planet", r"planet|exoplanet|jupiter|saturn|venus|mercury|neptune|uranus|pluto|rogue planet|habitable|trappist|proxima|europa|titan|io|enceladus",
     ["planet space", "exoplanet", "solar system planets"], r"planet|exoplanet|jupiter|saturn|venus|mercury|neptune|uranus|pluto|europa|titan|io|gas giant"),
    ("small bodies", r"comet|asteroid|meteor|meteorite|bennu|apophis|oumuamua|kuiper|oort|halley",
     ["comet space", "asteroid space", "meteor"], r"comet|asteroid|meteor|meteorite|kuiper|bennu|apophis"),
    ("aurora", r"aurora|northern lights|southern lights|borealis",
     ["aurora borealis", "northern lights space"], r"aurora|northern lights|southern lights|borealis"),
    ("astronaut", r"astronaut|iss|space station|spacewalk|cosmonaut|microgravity|zero gravity|gaganyaan",
     ["astronaut space", "space station orbit", "spacewalk"], r"astronaut|space station|iss|spacewalk|cosmonaut|spacecraft|orbit"),
    ("telescope", r"telescope|radio|signal|observatory|jwst|james webb|hubble|antenna|frb|seti",
     ["space telescope", "hubble telescope", "observatory"], r"telescope|radio|observatory|antenna|satellite|jwst|webb|hubble"),
    ("spacecraft", r"spacecraft|satellite|probe|rover|voyager|orbiter|lander|starship|parker|cassini|juno|magellan|mission",
     ["spacecraft space", "space probe", "satellite orbit"], r"spacecraft|satellite|probe|rover|voyager|orbiter|lander|cassini|juno|space station"),
    ("earth", r"earth|prithvi|globe|atmosphere|ozone|magnetic field|magnetosphere",
     ["earth from space", "planet earth orbit"], r"earth|globe|planet|orbit|atmosphere"),
    ("spacetime", r"spacetime|space time|wormhole|gravitational|relativity|time dilation|warp|einstein|gravity",
     ["spacetime gravity", "black hole space", "wormhole"], r"spacetime|space time|wormhole|gravitational|relativity|warp|einstein|black hole|gravity"),
    ("stars", r"star|stellar|constellation|betelgeuse|sirius|night sky|binary",
     ["stars cosmos", "night sky stars", "starry space"], r"star|stellar|constellation|night sky|starry|milky way|galaxy"),
]
STOCK_TOPICS = [(n, _wb(trig), qs, match) for n, trig, qs, match in _STOCK_RAW]
GENERIC_SPACE_RX = _wb(
    r"space|galax\w*|nebula\w*|star|stellar|universe|cosmos|cosmic|planet|astronomy|milky way|"
    r"supernova|telescope|satellite|moon|lunar|sun|solar|aurora|comet|asteroid|astronaut|orbit|"
    r"constellation|night sky|black hole|quasar|exoplanet"
)
GENERIC_STOCK_QUERIES = ["deep space nebula", "milky way galaxy", "stars cosmos", "planet space"]
_SEARCH_CACHE = {}

# Real space footage is ALWAYS preferred over synthetic sphere diagrams
REAL_MEDIA_FOR_DIAGRAM_SCENES = True
FALLBACK_TIERS = ("strict", "scene", "reel", "generic")


def _scene_text(s):
    return " ".join([
        str(s.get("subject", "")),
        " ".join(s.get("visual_keywords") or []),
        " ".join(s.get("search_queries") or []),
        str(s.get("visual_concept", "")),
        str(s.get("caption_en", "")),
    ])


def stock_plan(text, by="position", cap=4):
    t = _norm_text(text)
    found = []
    for name, trig, qs, match in STOCK_TOPICS:
        ms = list(trig.finditer(t))
        if ms:
            found.append((ms[0].start() if by == "position" else -len(ms), ms[0].start(), name, qs, match))
    found.sort(key=lambda x: (x[0], x[1]))
    found = found[:2]
    queries, patterns = [], []
    ent = primary_entity(t)
    if ent:
        aliases = [a for a in ENTITY_ALIASES.get(ent, [ent]) if not _DEVANAGARI.search(a)] or [ent]
        q = " ".join(re.sub(r"[^a-z0-9 ]", " ", aliases[0].lower()).split()[:3])
        if q:
            queries.append(q)
        patterns.append("|".join(re.escape(_norm_text(a)) for a in aliases))
    for _, _, _, qs, match in found:
        for q in qs:
            if q not in queries:
                queries.append(q)
        patterns.append(match)
    if not queries:
        return [], None
    return queries[:cap], _wb("|".join(patterns))


def _loose(tokens):
    out = set(tokens)
    for t in tokens:
        if len(t) > 4 and t.endswith("e"):
            out.add(t[:-1])
    return out


def scene_terms(scene):
    subj = scene["subject"].lower().strip()
    ent = primary_entity(subj)
    aliases = {subj}
    if ent:
        aliases |= {a.lower() for a in ENTITY_ALIASES.get(ent, []) if not _DEVANAGARI.search(a)}
        aliases.add(ent)
    words = {w for w in _tokens(subj) if len(w) > 3 and w not in _GENERIC}
    support = set()
    for k in scene["visual_keywords"] + scene["search_queries"]:
        support |= _tokens(k)
    support -= _STOP
    spec_words = _loose((words | support) - _GENERIC - _STOP)
    _, topic_rx = stock_plan(_scene_text(scene), "position", cap=3)
    scene_bodies = find_entities(_scene_text(scene)) & SOLAR_BODIES
    return {
        "subject": subj,
        "entity": ent,
        "aliases": aliases,
        "subj_words": words,
        "support": support,
        "spec_words": spec_words,
        "topic_rx": topic_rx,
        "scene_bodies": scene_bodies,
        "launch_ok": bool(
            LAUNCH_RX.search(" ".join(scene["visual_keywords"] + [scene["visual_concept"], scene["caption_en"]]))
        ),
    }


def related_match(meta, terms, body):
    toks = _loose(_tokens(body))
    word_hits = len(_loose(terms["subj_words"]) & toks)
    spec = terms["spec_words"] & toks
    t_hits = 0
    if terms.get("topic_rx") is not None:
        t_hits = len({m.group(0) for m in terms["topic_rx"].finditer(_norm_text(body))})
    if not (len(spec) >= 2 or (word_hits >= 1 and t_hits >= 1)):
        return None
    other = find_entities(" ".join([meta.get("title", ""), meta.get("tags", ""), meta.get("slug", "")])) & SOLAR_BODIES
    other -= terms["scene_bodies"]
    if other:
        return -4, [f"about {', '.join(sorted(other))}"]
    score = 1.0 + 1.2 * min(4, len(spec)) + 0.8 * min(3, t_hits)
    return round(score, 2), [f"related: {len(spec)} specific words, {t_hits} topic words"]


def _has_alias(text, aliases):
    t = _norm_text(text)
    return any(_alias_regex(_norm_text(a)).search(t) for a in aliases if a)


def _candidate_dims(meta):
    """Extracts (width, height) cleanly across Pixabay video/image, Pexels, and NASA metadata."""
    w = int(meta.get("w") or 0)
    h = int(meta.get("h") or 0)
    if w > 0 and h > 0:
        return w, h
    raw = meta.get("raw") or {}
    if not isinstance(raw, dict):
        return 0, 0
    if raw.get("imageWidth") and raw.get("imageHeight"):
        return int(raw["imageWidth"]), int(raw["imageHeight"])
    if raw.get("width") and raw.get("height"):
        return int(raw["width"]), int(raw["height"])
    vids = raw.get("videos")
    if isinstance(vids, dict):
        for q in ("large", "medium", "small", "tiny"):
            v = vids.get(q)
            if isinstance(v, dict) and v.get("width") and v.get("height"):
                return int(v["width"]), int(v["height"])
    return 0, 0


def _orientation_bonus(meta):
    """Strong bonus for vertical (9:16-friendly) clips/images, while still letting far superior matches win."""
    w, h = _candidate_dims(meta)
    if w <= 0 or h <= 0:
        return 0.0
    aspect = w / h
    if aspect <= 0.85:
        return 2.2
    if aspect <= 1.05:
        return 0.9
    return 0.0


def score_candidate(meta, terms):
    title = meta.get("title", "")
    body = " ".join([title, meta.get("description", ""), meta.get("tags", ""), meta.get("slug", "")])
    reasons = []
    if OFFTOPIC.search(title) or OFFTOPIC.search(meta.get("tags", "")) or OFFTOPIC.search(meta.get("slug", "")):
        return -10, ["off-topic words"]
    if LAUNCH_RX.search(title + " " + meta.get("tags", "")) and not terms["launch_ok"]:
        return -10, ["unrelated rocket launch"]
    in_title = _has_alias(title, terms["aliases"])
    in_body = in_title or _has_alias(body, terms["aliases"])
    word_hits = len(terms["subj_words"] & _tokens(body))
    if not in_body and (not terms["subj_words"] or word_hits < max(1, min(2, len(terms["subj_words"])))):
        rel = related_match(meta, terms, body)
        if rel is None:
            return -5, [f"subject '{terms['subject']}' not in metadata"]
        sc_r, why_r = rel
        if sc_r > 0:
            sc_r = round(sc_r + _orientation_bonus(meta), 2)
        return sc_r, why_r
    other = find_entities(title) & SOLAR_BODIES
    if terms["entity"]:
        other -= {terms["entity"], ENTITY_PARENT.get(terms["entity"], "")}
        other -= {e for e, p in ENTITY_PARENT.items() if p == terms["entity"]}
    if other and not in_title:
        return -4, [f"title is about {', '.join(sorted(other))}"]
    score = 0.0
    if in_title:
        score += 4
        reasons.append("subject in title")
    elif in_body:
        score += 2
        reasons.append("subject in description/tags")
    else:
        score += 1.0 * word_hits
        reasons.append(f"{word_hits} subject words")
    sup = len(terms["support"] & _tokens(body))
    score += min(5, sup) * 0.85
    spec_hits = len(terms["spec_words"] & _loose(_tokens(body)))
    score += min(4, spec_hits) * 0.75
    if other:
        score -= 1.8
    if VIDEO_GOOD.search(body):
        score += 0.6
    if meta.get("source") == "nasa":
        score += 1.6 if meta.get("kind") == "video" else 1.3
    ob = _orientation_bonus(meta)
    if ob > 0:
        score += ob
        reasons.append("vertical/portrait" if ob >= 2.0 else "square")
    return round(score, 2), reasons


MIN_RELEVANCE = 2.8


def _nasa_search(query, media_type):
    r = http_get(f"{URL_NASA_API}/search", params={"q": query, "media_type": media_type, "page_size": 40}, timeout=20)
    r.raise_for_status()
    return r.json().get("collection", {}).get("items", [])


def _nasa_assets(nasa_id):
    r = http_get(f"{URL_NASA_API}/asset/{urllib.parse.quote(nasa_id)}", timeout=20)
    r.raise_for_status()
    return [
        _q(clean_url(i["href"]).replace("http://", "https://"))
        for i in r.json().get("collection", {}).get("items", [])
        if i.get("href")
    ]


def nasa_candidates(query, kind):
    """Queries NASA's free Image & Video Library (no API key required); broadens video query if sparse."""
    out, seen_ids = [], set()

    def _collect(q_str):
        for it in _nasa_search(q_str, kind):
            d = (it.get("data") or [{}])[0]
            nid = d.get("nasa_id")
            if not nid or nid in seen_ids:
                continue
            seen_ids.add(nid)
            out.append({
                "source": "nasa",
                "id": f"nasa_{nid}",
                "nasa_id": nid,
                "kind": kind,
                "title": str(d.get("title", "")),
                "description": str(d.get("description", ""))[:700],
                "tags": " ".join(map(str, d.get("keywords") or [])),
                "slug": "",
                "page": f"{host('images', 'nasa', 'gov')}/details/{nid}",
                "license": "NASA media (public domain unless noted)",
            })

    try:
        _collect(query)
        # NASA video library often indexes under crisp 1-2 word astronomical subjects
        if kind == "video" and len(out) < 6:
            words = [w for w in query.split() if len(w) > 2]
            if len(words) > 2:
                _collect(" ".join(words[:2]))
    except Exception as e:
        log(f"[NASA] {kind} '{query}': {redact(e)[:100]}")
    return out


def nasa_resolve(c):
    hrefs = _nasa_assets(c["nasa_id"])
    if c["kind"] == "video":
        vids = [h for h in hrefs if h.lower().endswith(".mp4")]
        order = ["~large", "~medium", "~orig", "~mobile"]
    else:
        vids = [h for h in hrefs if re.search(r"\.(jpe?g|png)$", h, re.I) and "~thumb" not in h and "~small" not in h]
        order = ["~large", "~orig", "~medium"]

    def rank(h):
        hl = h.lower()
        for i, tag in enumerate(order):
            if tag in hl:
                return i
        return len(order)

    return sorted(vids, key=rank)[:3]


def _pixabay(kind, params):
    for key in rotated(PIXABAY_KEYS):
        try:
            r = http_get(
                f"{URL_PIXABAY}/api/{'videos/' if kind == 'video' else ''}",
                params={"key": key, **params},
                timeout=15,
            )
            if r.status_code == 200:
                return r.json().get("hits", [])
            log(f"[Pixabay] HTTP {r.status_code}")
            if r.status_code == 429:
                time.sleep(2)
        except Exception as e:
            log(f"[Pixabay] {redact(e)[:120]}")
    return []


def _slug_words(url):
    path = urllib.parse.urlparse(str(url or "")).path
    return " ".join(re.findall(r"[a-z]+", path.lower().replace("videos", " ").replace("photos", " ")))


def pixabay_candidates(query, kind, page=1):
    if not PIXABAY_KEYS:
        return []
    extra = {"page": page} if page > 1 else {}
    if kind == "video":
        hits = _pixabay("video", {"q": query[:100], "video_type": "all", "per_page": 35, "safesearch": "true", **extra})
    else:
        # Prefer vertical images first for 9:16 Reels, then blend general hits if sparse
        hits = _pixabay(
            "image",
            {"q": query[:100], "image_type": "all", "orientation": "vertical", "per_page": 25, "safesearch": "true", "min_height": 1000, **extra},
        )
        if len(hits) < 10:
            seen_h = {h.get("id") for h in hits}
            more = _pixabay(
                "image",
                {"q": query[:100], "image_type": "all", "per_page": 25, "safesearch": "true", "min_width": 1000, **extra},
            )
            hits.extend(h for h in more if h.get("id") not in seen_h)
    out = []
    for hit in hits:
        cid = f"pixabay_{hit['id']}" if kind == "video" else f"pixabay_img_{hit['id']}"
        w, h = _candidate_dims({"raw": hit})
        out.append({
            "source": "pixabay",
            "id": cid,
            "kind": kind,
            "title": "",
            "description": "",
            "tags": str(hit.get("tags", "")),
            "slug": _slug_words(hit.get("pageURL")),
            "raw": hit,
            "w": w,
            "h": h,
            "page": hit.get("pageURL", ""),
            "duration": hit.get("duration", 0),
            "license": "Pixabay Content License",
        })
    return out


def _pick_renditions(items):
    def adequate(w, h):
        return (w >= W and h >= H) if h > w else (w >= min(FIT_FG_W, 1920))

    good = sorted([x for x in items if adequate(x[0], x[1])], key=lambda x: x[0] * x[1])
    rest = sorted([x for x in items if not adequate(x[0], x[1])], key=lambda x: -x[0] * x[1])
    return [x[2] for x in good + rest][:3]


def pixabay_resolve(c):
    hit = c["raw"]
    if c["kind"] == "image":
        return [hit["largeImageURL"]] if hit.get("largeImageURL") else []
    rends = [(q, v) for q, v in (hit.get("videos") or {}).items() if v.get("url")]
    return [v["url"] for _, v in _pick_renditions([(v.get("width", 0), v.get("height", 0), (q, v)) for q, v in rends])]


def pexels_candidates(query, kind):
    if not PEXELS_KEYS:
        return []
    out = []
    for key in rotated(PEXELS_KEYS)[:2]:
        try:
            if kind == "video":
                r = http_get(
                    f"{URL_PEXELS}/videos/search",
                    headers={"Authorization": key},
                    params={"query": query, "orientation": "portrait", "per_page": 20},
                    timeout=15,
                )
                if r.status_code != 200:
                    log(f"[Pexels] HTTP {r.status_code}")
                    continue
                vids = r.json().get("videos", [])
                if len(vids) < 6:
                    r2 = http_get(
                        f"{URL_PEXELS}/videos/search",
                        headers={"Authorization": key},
                        params={"query": query, "per_page": 15},
                        timeout=15,
                    )
                    if r2.status_code == 200:
                        seen_v = {v["id"] for v in vids}
                        vids.extend(v for v in r2.json().get("videos", []) if v["id"] not in seen_v)
                for v in vids:
                    out.append({
                        "source": "pexels",
                        "id": f"pexels_{v['id']}",
                        "kind": "video",
                        "title": "",
                        "description": "",
                        "tags": "",
                        "slug": _slug_words(v.get("url")),
                        "raw": v,
                        "w": int(v.get("width") or 0),
                        "h": int(v.get("height") or 0),
                        "page": v.get("url", ""),
                        "duration": v.get("duration", 0),
                        "license": "Pexels License",
                    })
            else:
                r = http_get(
                    f"{URL_PEXELS}/v1/search",
                    headers={"Authorization": key},
                    params={"query": query, "orientation": "portrait", "per_page": 20},
                    timeout=15,
                )
                if r.status_code != 200:
                    log(f"[Pexels] photo HTTP {r.status_code}")
                    continue
                for p in r.json().get("photos", []):
                    out.append({
                        "source": "pexels",
                        "id": f"pexels_img_{p['id']}",
                        "kind": "image",
                        "title": str(p.get("alt") or ""),
                        "description": "",
                        "tags": str(p.get("alt") or ""),
                        "slug": _slug_words(p.get("url")),
                        "raw": p,
                        "w": int(p.get("width") or 0),
                        "h": int(p.get("height") or 0),
                        "page": p.get("url", ""),
                        "duration": 0,
                        "license": "Pexels License",
                    })
            break
        except Exception as e:
            log(f"[Pexels] {redact(e)[:120]}")
    return out


def pexels_resolve(c):
    if c["kind"] == "image":
        src = (c["raw"].get("src") or {})
        return [u for u in (src.get("large2x"), src.get("original"), src.get("large")) if u][:3]
    files = [f for f in c["raw"].get("video_files", []) if f.get("link") and f.get("width") and f.get("height")]
    return [f["link"] for f in _pick_renditions([(f["width"], f["height"], f) for f in files])]


SOURCES = {
    "nasa": (nasa_candidates, nasa_resolve),
    "pixabay": (pixabay_candidates, pixabay_resolve),
    "pexels": (pexels_candidates, pexels_resolve),
}


def score_topical(meta, terms, rx, bonus_rx=None):
    title, tags, slug = meta.get("title", ""), meta.get("tags", ""), meta.get("slug", "")
    if OFFTOPIC.search(title) or OFFTOPIC.search(tags) or OFFTOPIC.search(slug):
        return -10, ["off-topic words"]
    if LAUNCH_RX.search(title + " " + tags) and not terms["launch_ok"]:
        return -10, ["unrelated rocket launch"]
    body = _norm_text(" ".join([title, meta.get("description", ""), tags, slug]))
    hits = {m.group(0) for m in rx.finditer(body)}
    if not hits:
        return -5, ["not about this topic"]
    ent = terms["entity"]
    if ent and ent in SOLAR_BODIES:
        other = find_entities(" ".join([title, tags, slug])) & SOLAR_BODIES
        other -= {ent, ENTITY_PARENT.get(ent, "")}
        other -= {e for e, par in ENTITY_PARENT.items() if par == ent}
        if other and ent not in find_entities(body):
            return -4, [f"about {', '.join(sorted(other))}"]
    score = 1.0 * min(4, len(hits))
    reasons = [f"{len(hits)} topic words"]
    if bonus_rx is not None:
        b = {m.group(0) for m in bonus_rx.finditer(body)}
        if b:
            score += 1.5 * min(3, len(b))
            reasons.append(f"{len(b)} reel-topic words")
    if _has_alias(body, terms["aliases"]):
        score += 2
        reasons.append("scene subject in metadata")
    sup = len(terms["support"] & _tokens(body))
    score += min(5, sup) * 0.4
    if VIDEO_GOOD.search(body):
        score += 0.5
    if meta.get("source") == "nasa":
        score += 1.2 if meta.get("kind") == "video" else 1.0
    ob = _orientation_bonus(meta)
    if ob > 0:
        score += ob
        reasons.append("vertical/portrait" if ob >= 2.0 else "square")
    return round(score, 2), reasons


def _search_cached(name, q, kind, page=1):
    key = (name, q, kind, page)
    if key not in _SEARCH_CACHE:
        if page > 1:
            first = _SEARCH_CACHE.get((name, q, kind, 1)) or []
            if name != "pixabay" or len(first) < 30:
                _SEARCH_CACHE[key] = []
                return []
            _SEARCH_CACHE[key] = pixabay_candidates(q, kind, page)
        else:
            _SEARCH_CACHE[key] = SOURCES[name][0](q, kind)
    return [dict(c) for c in _SEARCH_CACHE[key]]


def rank_fallback_candidates(scene, kind, used, tier, reel_text=""):
    """
    Realistic acceptance thresholds so Pixabay/Pexels/NASA space videos are selected
    instead of falling back to colored circle diagrams.
    """
    terms = scene_terms(scene)
    bonus = None
    if tier == "scene":
        queries, rx = stock_plan(_scene_text(scene), "position", cap=3)
        pages, minimum = (1,), 1.5
    elif tier == "reel":
        queries, rx = stock_plan(reel_text, "count", cap=4)
        pages, minimum = (1, 2), 1.2
    else:
        rq, bonus = stock_plan(reel_text, "count", cap=2)
        queries = list(dict.fromkeys(rq + GENERIC_STOCK_QUERIES))[:5]
        rx = GENERIC_SPACE_RX
        pages, minimum = (1, 2), 1.0
    if not queries or rx is None:
        return []
    pool, seen = [], set()
    for q in queries:
        for page in pages:
            for name in SOURCES:
                if page > 1 and name != "pixabay":
                    continue
                for c in _search_cached(name, q, kind, page):
                    if c["id"] in seen or c["id"] in used:
                        continue
                    seen.add(c["id"])
                    if kind == "video" and c.get("duration") and float(c["duration"]) < 3:
                        continue
                    sc, why = score_topical(c, terms, rx, bonus)
                    c["score"], c["why"], c["query"] = sc, why, q
                    pool.append(c)
    ok = sorted([c for c in pool if c["score"] >= minimum], key=lambda c: (-c["score"], c["id"]))
    log(
        f"   scene {scene['index'] + 1} [{kind}] tier '{tier}' ({' | '.join(queries[:3])}): "
        f"{len(ok)} usable / {len(pool) - len(ok)} rejected"
    )
    return ok


def broadened_queries(scene, tried):
    words = [w for w in re.findall(r"[a-z0-9]+", scene["subject"].lower()) if len(w) > 2]
    cands = [" ".join(words[i:i + 2]) for i in range(len(words) - 1)] + list(scene["visual_keywords"])
    out = []
    for q in cands:
        q = " ".join(re.sub(r"[^a-z0-9 ]", " ", str(q).lower()).split()[:3])
        if not q or q in tried or q in out or q in ABSTRACT_QUERY:
            continue
        if all(w in _GENERIC or w in _STOP for w in q.split()):
            continue
        out.append(q)
    return out[:3]


def rank_scene_candidates(scene, kind, used):
    terms = scene_terms(scene)
    pool, seen = [], set()

    def collect(queries):
        for q in queries:
            for name in SOURCES:
                for c in _search_cached(name, q, kind, 1):
                    if c["id"] in seen:
                        continue
                    seen.add(c["id"])
                    if c["id"] in used:
                        continue
                    if kind == "video" and c.get("duration") and float(c["duration"]) < 3:
                        continue
                    s, why = score_candidate(c, terms)
                    c["score"], c["why"], c["query"] = s, why, q
                    pool.append(c)

    collect(scene["search_queries"])
    ok = sorted([c for c in pool if c["score"] >= MIN_RELEVANCE], key=lambda c: (-c["score"], c["id"]))
    if not ok:
        extra = broadened_queries(scene, set(scene["search_queries"]))
        if extra:
            collect(extra)
            ok = sorted([c for c in pool if c["score"] >= MIN_RELEVANCE], key=lambda c: (-c["score"], c["id"]))
    log(f"   scene {scene['index'] + 1} [{kind}] strict '{terms['subject']}': {len(ok)} relevant / {len(pool) - len(ok)} rejected")
    return ok


def fetch_scene_asset(scene, kind, need, used, workdir=TEMP_DIR, tier="strict", reel_text=""):
    ext = "mp4" if kind == "video" else "jpg"
    raw = os.path.join(workdir, f"raw_{scene['index']}.{ext}")
    ranked = (
        rank_scene_candidates(scene, kind, used)
        if tier == "strict"
        else rank_fallback_candidates(scene, kind, used, tier, reel_text)
    )
    for c in ranked[:4]:
        try:
            urls = SOURCES[c["source"]][1](c)
        except Exception as e:
            log(f"      resolve failed {c['id']}: {redact(e)[:100]}")
            continue
        for url in urls:
            if not download_file(url, raw, MAX_VIDEO_MB if kind == "video" else MAX_IMAGE_MB):
                continue
            info = probe_media(raw)
            if not info:
                os.remove(raw)
                continue
            if kind == "video":
                if info["kind"] != "video" or info["width"] < 480 or info["duration"] < min(2.5, need * 0.45):
                    os.remove(raw)
                    continue
            elif info["width"] < 640 or info["height"] < 480:
                os.remove(raw)
                continue
            used.add(c["id"])
            return {
                "kind": kind,
                "path": raw,
                "duration": info["duration"],
                "id": c["id"],
                "w": info["width"],
                "h": info["height"],
                "source": c["source"],
                "url": clean_url(url),
                "page": c.get("page", ""),
                "title": (c["title"] or c["tags"] or c["slug"])[:160],
                "score": c["score"],
                "why": c["why"],
                "query": c["query"],
                "license": c.get("license", ""),
                "tier": tier,
            }
    return None


def select_scene_media(scenes, timeline, history, workdir=TEMP_DIR, use_host_finale=False):
    os.makedirs(workdir, exist_ok=True)
    used = set(history.get("media_ids", []))
    for e in history.get("entries", []):
        used |= set(e.get("asset_ids") or [])
    chosen = []
    reel_text = " ".join(_scene_text(x) for x in scenes)
    last_idx = len(scenes) - 1

    for s in scenes:
        if use_host_finale and s["index"] == last_idx:
            clip = {
                "kind": "host_finale",
                "id": "host_finale_bg",
                "source": "host",
                "score": 10.0,
                "w": W,
                "h": H,
                "title": "Fullscreen Host Observatory Finale",
            }
            s["render_kind"] = "host_finale"
            log(f"   scene {s['index'] + 1}: HOST FINALE (fullscreen observatory avatar)")
            chosen.append(clip)
            continue

        need = timeline["frames"][s["index"]] / FPS
        clip = None
        order = {
            "video": ["video", "image"],
            "image": ["image", "video"],
            "diagram": ["video", "image"] if REAL_MEDIA_FOR_DIAGRAM_SCENES else [],
        }[s["media"]]

        for tier in (FALLBACK_TIERS if order else ()):
            for kind in order:
                clip = fetch_scene_asset(s, kind, need, used, workdir, tier, reel_text)
                if clip:
                    break
            if clip:
                break

        if not clip:
            log(f"   scene {s['index'] + 1}: all media APIs empty -> last-resort space graphic")
            clip = {
                "kind": "diagram",
                "id": f"diagram_{s['index']}",
                "source": "generated",
                "score": None,
                "title": " / ".join(s["diagram"]["labels"]),
            }
        else:
            log(
                f"   scene {s['index'] + 1}: {clip['kind'].upper()} {clip['id']} score={clip['score']} "
                f"({clip['w']}x{clip['h']}) [{clip.get('tier', 'strict')}]"
            )
        s["render_kind"] = clip["kind"]
        chosen.append(clip)
    return chosen


# ==========================================================================================
# 10. HOST AVATAR + STUDIO RENDER (720x1280 @ 60fps, frame-exact)
# ==========================================================================================
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-color_range", "tv", "-r", str(FPS)]


def _find_asset(filename, extra_dirs=None):
    if not filename:
        return None
    if os.path.isabs(filename) and os.path.isfile(filename):
        return filename
    for d in list(extra_dirs or []) + [os.getcwd(), SCRIPT_DIR]:
        cand = os.path.join(d, filename)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def resolve_host_assets(search_dirs=None):
    """Locates the background-removed PiP host PNGs and full-background observatory finale PNGs."""
    pip_closed = _find_asset(HOST_CLOSED_NOBG, search_dirs) if ENABLE_HOST_AVATAR else None
    pip_open = _find_asset(HOST_OPEN_NOBG, search_dirs) if ENABLE_HOST_AVATAR else None
    bg_closed = _find_asset(HOST_CLOSED_BG, search_dirs) if (ENABLE_HOST_AVATAR and ENABLE_HOST_FINALE) else None
    bg_open = _find_asset(HOST_OPEN_BG, search_dirs) if (ENABLE_HOST_AVATAR and ENABLE_HOST_FINALE) else None
    return {
        "has_pip": bool(pip_closed and pip_open),
        "pip_closed_src": pip_closed,
        "pip_open_src": pip_open,
        "has_finale": bool(bg_closed and bg_open),
        "bg_closed_src": bg_closed,
        "bg_open_src": bg_open,
    }


def _render_pip_badge(src_png, out_png, speaking=False):
    """
    Renders a crisp circular translucent-glass PiP avatar badge (HOST_PIP_SIZE x HOST_PIP_SIZE RGBA)
    from a background-removed portrait PNG. Geometry, offset, and ring are 100% IDENTICAL between
    closed and open states so ONLY the mouth moves (zero up/down head wobble!).
    """
    s = HOST_PIP_SIZE
    c = s / 2.0
    ring_w = max(4.0, round(s * 0.018, 1))
    r_out = c - 2.4
    r_in = r_out - ring_w
    pad = int(round(s * 0.055))
    fg_s = s - pad * 2
    y_off = pad  # Strictly locked identical for closed and open -> zero vertical face movement
    ring_r, ring_g, ring_b = 236, 190, 82
    bg_r, bg_g, bg_b, bg_a = 10, 16, 36, 192

    fc = (
        f"color=c=black@0.0:s={s}x{s}:d=1,format=rgba,"
        f"geq=r='{bg_r}':g='{bg_g}':b='{bg_b}':a='if(lte(hypot(X-{c},Y-{c}),{r_in}),{bg_a},0)'[disc];"
        f"[0:v]format=rgba,"
        f"crop='min(iw,ih)*0.82':'min(iw,ih)*0.82':'(iw-ow)/2':'if(gt(ih/iw,1.5),ih*0.215,ih*0.055)',"
        f"scale={fg_s}:{fg_s}:flags=lanczos[fg];"
        f"[disc][fg]overlay=x={(s - fg_s) // 2}:y={y_off}:format=auto,format=rgba,"
        f"geq="
        f"r='if(between(hypot(X-{c},Y-{c}),{r_in},{r_out}),{ring_r},r(X,Y))':"
        f"g='if(between(hypot(X-{c},Y-{c}),{r_in},{r_out}),{ring_g},g(X,Y))':"
        f"b='if(between(hypot(X-{c},Y-{c}),{r_in},{r_out}),{ring_b},b(X,Y))':"
        f"a='if(lt(hypot(X-{c},Y-{c}),{r_in}),alpha(X,Y),"
        f"if(lte(hypot(X-{c},Y-{c}),{r_out}),255,"
        f"if(lt(hypot(X-{c},Y-{c}),{r_out + 2.0}),255*(1-(hypot(X-{c},Y-{c})-{r_out})/2.0),0)))'[out]"
    )
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_png,
         "-filter_complex", fc, "-map", "[out]", "-frames:v", "1", out_png],
        timeout=60,
        what="host pip badge",
    )


def _render_full_host_frame(src_png, out_png):
    """Prepares a razor-sharp WxH fullscreen observatory host PNG (exact 9:16 alignment)."""
    vf = (
        f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={W}:{H}:(iw-{W})/2:(ih-{H})/2,"
        f"eq=contrast=1.04:saturation=1.06,vignette=PI/6,format=rgb24"
    )
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_png,
         "-vf", vf, "-frames:v", "1", out_png],
        timeout=60,
        what="host full frame",
    )


def prepare_host_assets(host_src, workdir=TEMP_DIR):
    """Pre-renders tiny RGBA PiP badges and 720x1280 fullscreen frames once per run."""
    os.makedirs(workdir, exist_ok=True)
    out = {"has_pip": False, "has_finale": False}
    if host_src.get("has_pip"):
        p_c = os.path.join(workdir, "host_pip_closed.png")
        p_o = os.path.join(workdir, "host_pip_open.png")
        _render_pip_badge(host_src["pip_closed_src"], p_c, speaking=False)
        _render_pip_badge(host_src["pip_open_src"], p_o, speaking=True)
        out.update(has_pip=True, pip_closed=p_c, pip_open=p_o)
    if host_src.get("has_finale"):
        f_c = os.path.join(workdir, "host_full_closed.png")
        f_o = os.path.join(workdir, "host_full_open.png")
        _render_full_host_frame(host_src["bg_closed_src"], f_c)
        _render_full_host_frame(host_src["bg_open_src"], f_o)
        out.update(has_finale=True, full_closed=f_c, full_open=f_o)
    return out


def write_lipsync_ffconcat(runs, closed_path, open_path, concat_path, fps=FPS):
    """Writes a frame-exact ffconcat script driving closed/open PNG swaps from audio RMS runs."""
    c_rel = os.path.basename(closed_path)
    o_rel = os.path.basename(open_path)
    lines = ["ffconcat version 1.0"]
    last_file = c_rel
    for st, cnt in runs:
        if cnt <= 0:
            continue
        fn = o_rel if st == 1 else c_rel
        lines.append(f"file '{fn}'")
        lines.append(f"duration {cnt / fps:.6f}")
        last_file = fn
    # FFmpeg concat demuxer requires the final file listed once more without duration
    lines.append(f"file '{last_file}'")
    with open(concat_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return concat_path


def render_host_finale_scene(idx, host_assets, lipsync_states, start_frame, frames, out, workdir=TEMP_DIR):
    """Renders the closing fullscreen observatory host scene strictly lip-synced to the audio RMS envelope."""
    runs = states_to_runs(lipsync_states, start_frame, start_frame + frames)
    ffcat = os.path.join(workdir, f"host_finale_{idx}.ffconcat")
    write_lipsync_ffconcat(runs, host_assets["full_closed"], host_assets["full_open"], ffcat, FPS)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", ffcat,
        "-vf", f"fps={FPS},scale={W}:{H}:out_range=tv,setsar=1,format=yuv420p",
        "-frames:v", str(frames), "-an", *X264, out,
    ]
    run_cmd(cmd, timeout=180, what=f"render host finale scene {idx + 1}")


def detect_crop(path, seek):
    try:
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-ss", f"{seek:.2f}", "-t", "2", "-i", path,
             "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", p.stderr)
        if found:
            return tuple(map(int, found[-1]))
    except Exception:
        pass
    return None


def _layout_filter(w, h, src="[0:v]", pre=""):
    aspect = w / max(1, h)
    if aspect <= 0.78:
        return f"{src}{pre}scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1[lay]"
    fg_w = FIT_FG_W if aspect >= 1.25 else int(W * 1.15)
    return (
        f"{src}{pre}split=2[l_a][l_b];"
        f"[l_a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
        f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.16:saturation=0.72[l_bg];"
        f"[l_b]scale={fg_w}:-2:flags=lanczos,crop='min(iw,{W})':'min(ih,{H})'[l_fg];"
        f"[l_bg][l_fg]overlay=(W-w)/2:(H-h)/2,setsar=1[lay]"
    )


def render_video_scene(idx, clip, frames, out):
    dur = frames / FPS
    raw_dur = clip["duration"]
    seek, pre_in, speed = 0.0, [], ""
    if raw_dur >= dur + 0.4:
        seek = round(min(max(0.25, (raw_dur - dur) * 0.30), 40.0), 2)
    elif raw_dur * 1.6 >= dur:
        speed = f"setpts={dur / max(0.1, raw_dur) * 1.03:.4f}*PTS,"
    else:
        pre_in = ["-stream_loop", "-1"]
    crop_f = ""
    bars = detect_crop(clip["path"], seek)
    if bars:
        cw, ch, cx, cy = bars
        if cw * ch < 0.92 * clip["w"] * clip["h"] and cw >= 0.35 * clip["w"] and ch >= 0.35 * clip["h"]:
            crop_f = f"crop={cw}:{ch}:{cx}:{cy},"
            clip = dict(clip, w=cw, h=ch)
    fc = (
        _layout_filter(clip["w"], clip["h"], pre=f"{crop_f}{speed}fps={FPS},")
        + ";[lay]eq=contrast=1.08:saturation=1.15:gamma=0.98,vignette=PI/5,scale=out_range=tv,format=yuv420p[v]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{seek:.2f}", *pre_in, "-i", clip["path"],
        "-filter_complex", fc, "-map", "[v]", "-frames:v", str(frames), "-an", *X264, out,
    ]
    run_cmd(cmd, what=f"render scene {idx + 1}")


def render_still_scene(idx, image_path, frames, out, w, h):
    big_w, big_h = min(W * 2, 1620), min(H * 2, 2880)
    zin = idx % 2 == 0
    z = f"1+0.12*on/{frames}" if zin else f"1.12-0.12*on/{frames}"
    aspect = w / max(1, h)
    if aspect <= 0.78:
        base = f"[0:v]scale={big_w}:{big_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={big_w}:{big_h},setsar=1[b]"
    else:
        base = (
            f"[0:v]split=2[i_a][i_b];[i_a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,"
            f"crop={W // 4}:{H // 4},boxblur=10:2,scale={big_w}:{big_h},eq=brightness=-0.16:saturation=0.72[i_bg];"
            f"[i_b]scale={int(big_w * 1.18)}:-2:flags=lanczos,crop='min(iw,{big_w})':'min(ih,{big_h})'[i_fg];"
            f"[i_bg][i_fg]overlay=(W-w)/2:(H-h)/2,setsar=1[b]"
        )
    fc = (
        base
        + f";[b]zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={FPS},"
        f"eq=contrast=1.08:saturation=1.15:gamma=0.98,vignette=PI/5,scale=out_range=tv,format=yuv420p[v]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", image_path, "-filter_complex", fc,
        "-map", "[v]", "-frames:v", str(frames), "-an", *X264, out,
    ]
    run_cmd(cmd, what=f"render still {idx + 1}")


def make_last_resort_still(scene, out_png):
    """Deep-space starfield still used ONLY if every external media API failed for a scene."""
    big_w, big_h = W * 2, H * 2
    vf = (
        f"color=c=0x040714:s={big_w}x{big_h}:d=1,format=rgb24,"
        f"geq=r='4+14*(1-Y/H)':g='7+18*(1-Y/H)':b='20+36*(1-Y/H)',vignette=PI/4"
    )
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", vf, "-frames:v", "1", out_png],
        what="fallback starfield",
    )
    return out_png


def render_scene(idx, clip, scene, frames, workdir=TEMP_DIR, host_assets=None, lipsync_states=None, start_frame=0):
    out = os.path.join(workdir, f"norm_{idx}.mp4")
    if clip["kind"] == "host_finale" and host_assets and host_assets.get("has_finale") and lipsync_states is not None:
        render_host_finale_scene(idx, host_assets, lipsync_states, start_frame, frames, out, workdir)
    elif clip["kind"] == "video":
        render_video_scene(idx, clip, frames, out)
    elif clip["kind"] == "image":
        render_still_scene(idx, clip["path"], frames, out, clip["w"], clip["h"])
    else:
        png = make_last_resort_still(scene, os.path.join(workdir, f"diagram_{idx}.png"))
        render_still_scene(idx, png, frames, out, W * 2, H * 2)
    n = count_frames(out)
    if n != frames:
        raise RuntimeError(f"scene {idx + 1} rendered {n} frames, expected {frames}")
    return out


def count_frames(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
        timeout=120,
    )
    return int(out.decode().strip().split(",")[0])


def find_fonts_dir():
    for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/TTF"):
        if os.path.isdir(d):
            return d
    return None


def _stitch_scenes_xfade(norm_paths, timeline, out_path, xfade_frames=TRANSITION_FRAMES):
    """
    Stitches rendered scenes with smooth xfade transitions while preserving exact timeline cut points.
    Scenes 0..N-2 are rendered with `frames[i] + xfade_frames`, scene N-1 with `frames[N-1]`,
    so chaining xfade at exact cut offsets produces exactly `timeline['total_frames']` frames.
    """
    n = len(norm_paths)
    if n == 1 or xfade_frames <= 0:
        lst = out_path + ".concat.txt"
        with open(lst, "w", encoding="utf-8") as f:
            for p in norm_paths:
                f.write(f"file '{os.path.abspath(p)}'\n")
        run_cmd(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
             "-c", "copy", out_path],
            what="concat",
        )
        return out_path

    transitions = ("fade", "dissolve", "smoothleft", "fade", "smoothup", "dissolve", "fade")
    xf_dur = xfade_frames / FPS
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for p in norm_paths:
        cmd.extend(["-i", p])

    fc = []
    for i in range(n):
        fc.append(f"[{i}:v]settb=AVTB,fps={FPS},format=yuv420p[s{i}]")

    cur = "s0"
    acc_frames = 0
    for i in range(n - 1):
        acc_frames += timeline["frames"][i]
        offset = acc_frames / FPS
        # Always use clean fade into the final scene (especially for Host Finale)
        tr = "fade" if i == n - 2 else transitions[i % len(transitions)]
        nxt = f"x{i}"
        fc.append(f"[{cur}][s{i + 1}]xfade=transition={tr}:duration={xf_dur:.6f}:offset={offset:.6f}[{nxt}]")
        cur = nxt

    cmd.extend([
        "-filter_complex", ";".join(fc),
        "-map", f"[{cur}]", "-frames:v", str(timeline["total_frames"]), "-an", *X264, out_path,
    ])
    run_cmd(cmd, timeout=600, what="xfade stitch")
    return out_path


def assemble_reel(
    norm_paths,
    audio_wav,
    ass_path,
    timeline,
    out_path,
    workdir=TEMP_DIR,
    host_assets=None,
    lipsync_states=None,
    has_host_finale=False,
    xfade_frames=TRANSITION_FRAMES,
):
    stitched = os.path.join(workdir, "temp_stitched.mp4")
    _stitch_scenes_xfade(norm_paths, timeline, stitched, xfade_frames=xfade_frames)

    fonts = find_fonts_dir()
    ass_arg = ass_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    ass_filter = f"ass='{ass_arg}'" + (f":fontsdir='{fonts}'" if fonts else "")
    total = timeline["total"]
    total_frames = timeline["total_frames"]

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", stitched, "-i", audio_wav]
    fc_parts = []
    v_cur = "[0:v]"
    next_in = 2

    # 1. Audio-RMS driven Top-Right Host PiP (uses faceClosedNobg / faceOpenNobg; hidden during fullscreen finale)
    if host_assets and host_assets.get("has_pip") and lipsync_states is not None:
        pip_end_frame = (total_frames - timeline["frames"][-1]) if has_host_finale else total_frames
        pip_end_sec = pip_end_frame / FPS
        if pip_end_frame > 10:
            pip_runs = states_to_runs(lipsync_states, 0, pip_end_frame)
            pip_ffcat = os.path.join(workdir, "host_pip.ffconcat")
            write_lipsync_ffconcat(pip_runs, host_assets["pip_closed"], host_assets["pip_open"], pip_ffcat, FPS)
            cmd.extend(["-f", "concat", "-safe", "0", "-i", pip_ffcat])
            fade_out = f",fade=t=out:st={max(0.0, pip_end_sec - 0.16):.4f}:d=0.16:alpha=1" if has_host_finale else ""
            fc_parts.append(
                f"[{next_in}:v]fps={FPS},format=rgba,"
                f"fade=t=in:st=0:d=0.18:alpha=1{fade_out}[pip]"
            )
            fc_parts.append(
                f"{v_cur}[pip]overlay=x={HOST_PIP_X}:y={HOST_PIP_Y}:eof_action=pass:shortest=0[v_pip]"
            )
            v_cur = "[v_pip]"
            next_in += 1

    # 2. Sleek top retention progress bar (Aether Gold)
    bar_h = max(5, int(round(H * 0.0042)))
    fc_parts.append(f"color=c=0xFFD24D@0.92:s={W}x{bar_h}:r={FPS}:d={total + 0.5:.3f},format=rgba[pbar]")
    fc_parts.append(
        f"{v_cur}[pbar]overlay=x='-W+W*min(1,t/{max(0.1, total):.4f})':y=0:shortest=1[v_bar]"
    )
    v_cur = "[v_bar]"

    # 3. Kinetic ASS captions + hook + subtle brand tag
    fc_parts.append(f"{v_cur}{ass_filter},scale=out_range=tv,format=yuv420p[v]")
    fc_parts.append(f"[1:a]apad=whole_dur={total + AUDIO_TAIL_PAD:.6f}[a]")

    maxrate = "10M" if W >= 1080 else "8M"
    bufsize = "20M" if W >= 1080 else "16M"
    cmd.extend([
        "-filter_complex", ";".join(fc_parts),
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-profile:v", "high", "-level:v", "4.2",
        "-pix_fmt", "yuv420p", "-color_range", "tv", "-r", str(FPS), "-g", str(FPS * 2),
        "-maxrate", maxrate, "-bufsize", bufsize,
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
        "-t", f"{total + AUDIO_TAIL_PAD:.3f}", "-movflags", "+faststart", out_path,
    ])
    run_cmd(cmd, timeout=900, what="final encode")
    return out_path


def downscale_to_720p60(src_mp4, dst_mp4):
    """One-shot downscale from 1080p60 -> 720p60 (preserving 60fps & audio) if 1080p upload fails."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_mp4,
        "-vf", "scale=720:1280:flags=lanczos:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-profile:v", "high", "-level:v", "4.2",
        "-pix_fmt", "yuv420p", "-color_range", "tv", "-r", str(FPS), "-g", str(FPS * 2),
        "-maxrate", "6M", "-bufsize", "12M",
        "-c:a", "copy", "-movflags", "+faststart", dst_mp4,
    ]
    run_cmd(cmd, timeout=300, what="downscale 720p60")
    return dst_mp4


def _is_auth_error(err):
    s = str(err).lower()
    return any(k in s for k in ("oauth", "invalid_grant", "access token", "expired", "unauthorized", "permission", "401", "403"))


# ==========================================================================================
# 11. OUTPUT VALIDATION
# ==========================================================================================
def mp4_atom_order(path):
    order = []
    with open(path, "rb") as f:
        size_total = os.path.getsize(path)
        pos = 0
        while pos < size_total and len(order) < 50:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            size = int.from_bytes(hdr[:4], "big")
            typ = hdr[4:8].decode("latin-1")
            if size == 1:
                size = int.from_bytes(f.read(8), "big")
            elif size == 0:
                size = size_total - pos
            if size < 8:
                break
            order.append(typ)
            pos += size
    return order


def probe_streams(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=index,codec_type,codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,"
         "duration,sample_rate,channels:format=duration,format_name", "-of", "json", path],
        timeout=60,
    )
    return json.loads(out)


def validate_output(path, timeline, workdir=TEMP_DIR):
    problems = []
    info = probe_streams(path)
    vs = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    aus = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    props = {}
    if len(vs) != 1:
        problems.append(f"expected 1 video stream, found {len(vs)}")
    if len(aus) != 1:
        problems.append(f"expected 1 audio stream, found {len(aus)}")
    if vs:
        v = vs[0]
        props.update(
            width=v.get("width"),
            height=v.get("height"),
            vcodec=v.get("codec_name"),
            pix_fmt=v.get("pix_fmt"),
            fps=v.get("avg_frame_rate"),
        )
        if (v.get("width"), v.get("height")) != (W, H):
            problems.append(f"resolution {v.get('width')}x{v.get('height')} != {W}x{H}")
        if v.get("codec_name") != "h264":
            problems.append(f"video codec {v.get('codec_name')} != h264")
        if v.get("pix_fmt") != "yuv420p":
            problems.append(f"pix_fmt {v.get('pix_fmt')} != yuv420p")
        if v.get("r_frame_rate") != f"{FPS}/1" or v.get("avg_frame_rate") not in (f"{FPS}/1", f"{FPS * 1000}/1000"):
            problems.append(f"frame rate {v.get('r_frame_rate')} / {v.get('avg_frame_rate')} != {FPS}")
    vdur = float(vs[0].get("duration") or 0) if vs else 0.0
    adur = float(aus[0].get("duration") or 0) if aus else 0.0
    props.update(video_seconds=round(vdur, 3), audio_seconds=round(adur, 3))
    if aus:
        a = aus[0]
        props.update(acodec=a.get("codec_name"), sample_rate=a.get("sample_rate"), channels=a.get("channels"))
        if a.get("codec_name") != "aac":
            problems.append(f"audio codec {a.get('codec_name')} != aac")
        if adur + 0.3 < vdur:
            problems.append(f"audio ({adur:.2f}s) ends before video ({vdur:.2f}s)")
        if abs(adur - vdur) > 0.35:
            problems.append(f"audio/video duration mismatch ({adur:.2f}s vs {vdur:.2f}s)")
    if abs(vdur - timeline["total"]) > 0.1:
        problems.append(f"video is {vdur:.2f}s, timeline says {timeline['total']:.2f}s")
    if not (20.0 <= vdur <= 40.0):
        problems.append(f"final Reel duration {vdur:.2f}s is outside 20-40s")
    atoms = mp4_atom_order(path)
    props["faststart"] = "moov" in atoms and "mdat" in atoms and atoms.index("moov") < atoms.index("mdat")
    if not props["faststart"]:
        problems.append("moov atom is not before mdat (no faststart)")
    if aus:
        chk = os.path.join(workdir, "final_audio_check.wav")
        run_cmd(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
             "-c:a", "pcm_s16le", chk],
            what="audio extract",
        )
        sp = timeline["speech"]
        gaps = audio_gaps_in_narration(chk, sp[0][0], sp[-1][1])
        props["audio_gaps"] = gaps
        problems += [f"audio {g}" for g in gaps]
        data, sr = wav_read_mono16(chk)
        last = rms_db(data[int(max(0, sp[-1][1] - 0.6) * sr):int(sp[-1][1] * sr)])
        first = rms_db(data[int(sp[0][0] * sr):int(min(sp[0][1], sp[0][0] + 0.6) * sr)])
        props.update(first_words_db=round(first, 1), last_words_db=round(last, 1))
        if first < -40 or last < -40:
            problems.append(f"narration start/end too quiet ({first:.1f} / {last:.1f} dBFS)")
    if problems:
        raise RuntimeError("Output validation failed: " + "; ".join(problems))
    return props


# ==========================================================================================
# 12. INSTAGRAM GRAPH API PUBLISH
# ==========================================================================================
def _ig_json(res):
    try:
        return res.json()
    except Exception:
        return {"error": {"message": res.text[:200]}}


def ig_roots():
    graph_root = SCHEME + IG_GRAPH_HOST
    return graph_root, f"{graph_root}/{IG_API_VERSION}/{IG_USER_ID}"


def should_publish():
    return bool(AUTO_PUBLISH_IG) and not PUBLISH_BLOCKED


def preflight_instagram():
    if not (IG_USER_ID and IG_ACCESS_TOKEN):
        raise RuntimeError("IG_USER_ID / IG_ACCESS_TOKEN missing but AUTO_PUBLISH_IG is true.")
    _, base = ig_roots()
    res = _ig_json(requests.get(base, params={"fields": "id,username", "access_token": IG_ACCESS_TOKEN}, timeout=20))
    if "error" in res:
        raise RuntimeError(f"Instagram preflight failed: {redact(res['error'])}")
    log(f"[Instagram] Preflight OK for @{res.get('username', res.get('id'))}")
    try:
        q = _ig_json(
            requests.get(
                f"{base}/content_publishing_limit",
                params={"fields": "quota_usage,config", "access_token": IG_ACCESS_TOKEN},
                timeout=20,
            )
        )
        if q.get("data"):
            log(
                f"[Instagram] Publishing quota: {q['data'][0].get('quota_usage')} used / "
                f"{(q['data'][0].get('config') or {}).get('quota_total')} per 24h"
            )
    except Exception as e:
        log(f"[Instagram] quota check skipped: {redact(e)[:80]}")


def stage_video_public_url(video_path):
    headers = {"User-Agent": "SpaceReelsAgent/6.0"}
    try:
        with open(video_path, "rb") as f:
            res = requests.post(
                f"{URL_LITTERBOX}/resources/internals/api.php",
                headers=headers,
                data={"reqtype": "fileupload", "time": "24h"},
                files={"fileToUpload": ("reel.mp4", f, "video/mp4")},
                timeout=120,
            )
        res.raise_for_status()
        url = clean_url(res.text.strip())
        if url.startswith(SCHEME):
            return url
    except Exception as e:
        log(f"[Staging] Litterbox failed ({redact(e)[:100]}), trying 0x0.st...")
    try:
        with open(video_path, "rb") as f:
            res = requests.post(URL_0X0, headers=headers, files={"file": ("reel.mp4", f, "video/mp4")}, timeout=120)
        res.raise_for_status()
        url = clean_url(res.text.strip())
        if url.startswith(SCHEME):
            return url
    except Exception as e:
        log(f"[Staging] 0x0.st failed ({redact(e)[:100]}), trying tmpfiles.org...")
    with open(video_path, "rb") as f:
        res = requests.post(
            f"{URL_TMPFILES}/api/v1/upload",
            headers=headers,
            files={"file": ("reel.mp4", f, "video/mp4")},
            timeout=120,
        )
    res.raise_for_status()
    raw = clean_url(res.json()["data"]["url"].strip())
    return raw.replace(f"{URL_TMPFILES}/", f"{URL_TMPFILES}/dl/")


def publish_to_instagram(video_path, caption):
    if PUBLISH_BLOCKED:
        raise RuntimeError("Publishing is blocked in this process (self-test).")
    graph_root, base = ig_roots()
    container_id = None
    common = {
        "media_type": "REELS",
        "caption": caption,
        "share_to_feed": "true",
        "thumb_offset": "800",
        "access_token": IG_ACCESS_TOKEN,
    }
    try:
        log("[Instagram] Starting direct resumable upload...")
        init = _ig_json(requests.post(f"{base}/media", data={**common, "upload_type": "resumable"}, timeout=40))
        if "id" in init and "uri" in init:
            container_id = init["id"]
            with open(video_path, "rb") as f:
                blob = f.read()
            up = requests.post(
                clean_url(init["uri"]),
                headers={
                    "Authorization": f"OAuth {IG_ACCESS_TOKEN}",
                    "offset": "0",
                    "file_size": str(len(blob)),
                    "Content-Type": "application/octet-stream",
                },
                data=blob,
                timeout=180,
            )
            up.raise_for_status()
            log(f"[Instagram] Binary upload OK ({len(blob)} bytes)")
        else:
            log(f"[Instagram] Resumable init unavailable ({redact(init)[:160]}) - using public URL fallback.")
    except Exception as e:
        log(f"[Instagram] Direct upload failed ({redact(e)[:160]}) - using public URL fallback.")
        container_id = None

    if not container_id:
        url = stage_video_public_url(video_path)
        created = _ig_json(requests.post(f"{base}/media", data={**common, "video_url": url}, timeout=40))
        if "id" not in created:
            raise RuntimeError(f"Instagram container creation failed: {redact(created)}")
        container_id = created["id"]

    log(f"[Instagram] Container {container_id} created. Waiting for Meta to process...")
    for attempt in range(45):
        time.sleep(8)
        st = _ig_json(
            requests.get(
                f"{graph_root}/{IG_API_VERSION}/{container_id}",
                params={"fields": "status_code,status", "access_token": IG_ACCESS_TOKEN},
                timeout=20,
            )
        )
        code = st.get("status_code")
        if attempt % 3 == 0 or code in ("FINISHED", "ERROR"):
            log(f"[Instagram] Poll {attempt + 1}/45: {code} {st.get('status', '')}")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram processing error: {redact(st)}")
    else:
        raise TimeoutError("Instagram did not finish processing the Reel in time.")

    pub = {}
    for attempt in range(3):
        pub = _ig_json(
            requests.post(
                f"{base}/media_publish",
                data={"creation_id": container_id, "access_token": IG_ACCESS_TOKEN},
                timeout=40,
            )
        )
        if "id" in pub:
            break
        log(f"[Instagram] media_publish attempt {attempt + 1} failed: {redact(pub)[:200]}")
        time.sleep(10 * (attempt + 1))
    if "id" not in pub:
        raise RuntimeError(f"Instagram publish failed: {redact(pub)}")

    media_id = pub["id"]
    permalink = None
    log(f"[Instagram] SUCCESS - Reel ID {media_id}")
    try:
        pl = _ig_json(
            requests.get(
                f"{graph_root}/{IG_API_VERSION}/{media_id}",
                params={"fields": "permalink", "access_token": IG_ACCESS_TOKEN},
                timeout=20,
            )
        )
        permalink = pl.get("permalink")
        if permalink:
            log(f"[Instagram] {permalink}")
    except Exception as e:
        log(f"[Instagram] permalink lookup failed: {redact(e)[:80]}")
    return media_id, permalink


# ==========================================================================================
# 13. YOUTUBE SHORTS PUBLISH (YouTube Data API v3)
# ==========================================================================================
YT_SCOPES = ("/auth/youtube.upload", "/auth/youtube", "/auth/youtube.force-ssl", "/auth/youtubepartner")


def _yt_parse_json(raw, name):
    if not raw:
        return {}
    for decode in (lambda r: r, lambda r: base64.b64decode(r, validate=False).decode("utf-8")):
        try:
            data = json.loads(decode(raw))
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    raise RuntimeError(f"{name} is not valid JSON")


def yt_credentials():
    if not YT_TOKEN_JSON:
        raise RuntimeError("YT_TOKEN_JSON is empty")
    token = _yt_parse_json(YT_TOKEN_JSON, "YT_TOKEN_JSON")
    secrets = _yt_parse_json(YT_CLIENT_SECRETS_JSON, "YT_CLIENT_SECRETS_JSON")
    client = secrets.get("installed") or secrets.get("web") or secrets
    source = token if token.get("client_id") and token.get("client_secret") else client
    creds = (source.get("client_id"), source.get("client_secret"), token.get("refresh_token"))
    missing = [n for n, v in zip(("client_id", "client_secret", "refresh_token"), creds) if not v]
    if missing:
        raise RuntimeError(f"YouTube credentials are missing: {', '.join(missing)}")
    SECRET_VALUES.extend(v for v in creds[1:] if len(v) > 6 and v not in SECRET_VALUES)
    return creds


def yt_access_token():
    client_id, client_secret, refresh_token = yt_credentials()
    res = requests.post(
        f"{URL_GOOGLE_OAUTH}/token",
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    data = _ig_json(res)
    token = data.get("access_token")
    if not token:
        hint = ""
        if data.get("error") == "invalid_grant":
            hint = " -> refresh token expired or revoked; regenerate YT_TOKEN_JSON."
        raise RuntimeError(f"YouTube token refresh failed: {redact(data)[:300]}{hint}")
    SECRET_VALUES.append(token)
    granted = str(data.get("scope", "")).split()
    if granted and not any(g.endswith(YT_SCOPES) for g in granted):
        raise RuntimeError("YT_TOKEN_JSON has no upload permission; re-authorise with youtube.upload scope.")
    return token


def preflight_youtube():
    try:
        yt_access_token()
        log("[YouTube] Preflight OK (token refreshed)")
    except Exception as e:
        warn(f"YouTube preflight failed (Instagram will continue): {redact(e)[:400]}")


def youtube_metadata(script):
    def clean(text):
        return str(text or "").replace("<", "").replace(">", "").strip()

    suffix = " #Shorts"
    title = " ".join(clean(script.get("topic_title") or script.get("on_screen_hook") or "Space Facts").split())
    title = title[:100 - len(suffix)].rstrip() + suffix
    description = clean(script.get("instagram_caption"))
    if "#shorts" not in description.lower():
        description = f"{description} #Shorts".strip()
    description = description.encode("utf-8")[:4900].decode("utf-8", "ignore")
    tags, seen, used = [], set(), 0
    for raw in re.findall(r"#(\w+)", description) + list(script.get("key_entities") or []):
        tag = " ".join(clean(raw).replace(",", " ").split())
        if tag and tag.lower() not in seen and used + len(tag) + 3 <= 450:
            seen.add(tag.lower())
            tags.append(tag)
            used += len(tag) + 3
    privacy = YT_PRIVACY if YT_PRIVACY in ("public", "unlisted", "private") else "private"
    return {
        "snippet": {"title": title, "description": description, "tags": tags, "categoryId": "28"},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }


def publish_to_youtube(video_path, script):
    if PUBLISH_BLOCKED:
        raise RuntimeError("Publishing is blocked in this process (self-test).")
    auth = {"Authorization": f"Bearer {yt_access_token()}"}
    meta = youtube_metadata(script)
    with open(video_path, "rb") as f:
        blob = f.read()
    total = len(blob)

    log("[YouTube] Starting resumable upload...")
    init = requests.post(
        f"{URL_GOOGLE_API}/upload/youtube/v3/videos",
        params={"uploadType": "resumable", "part": "snippet,status"},
        headers={
            **auth,
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(total),
        },
        data=json.dumps(meta, ensure_ascii=False).encode("utf-8"),
        timeout=40,
    )
    session_url = init.headers.get("Location")
    if init.status_code != 200 or not session_url:
        raise RuntimeError(f"YouTube upload init failed (HTTP {init.status_code}): {redact(init.text)[:300]}")

    def received(res):
        m = re.search(r"-(\d+)$", res.headers.get("Range", ""))
        return int(m.group(1)) + 1 if m else 0

    offset, done = 0, None
    for attempt in range(4):
        try:
            headers = {**auth, "Content-Type": "video/mp4"}
            if offset:
                headers["Content-Range"] = f"bytes {offset}-{total - 1}/{total}"
            res = requests.put(session_url, headers=headers, data=blob[offset:], timeout=180, allow_redirects=False)
            if res.status_code in (200, 201):
                done = res
                break
            if res.status_code != 308 and res.status_code < 500:
                raise PermissionError(f"HTTP {res.status_code}: {redact(res.text)[:300]}")
            log(f"[YouTube] Upload attempt {attempt + 1} incomplete (HTTP {res.status_code})")
        except PermissionError as e:
            raise RuntimeError(f"YouTube rejected the upload: {e}")
        except requests.RequestException as e:
            log(f"[YouTube] Upload attempt {attempt + 1} interrupted: {redact(e)[:120]}")
        time.sleep(5 * (attempt + 1))
        try:
            st = requests.put(
                session_url,
                headers={**auth, "Content-Range": f"bytes */{total}"},
                timeout=40,
                allow_redirects=False,
            )
            if st.status_code in (200, 201):
                done = st
                break
            if st.status_code == 308:
                offset = received(st)
        except requests.RequestException as e:
            log(f"[YouTube] Status check failed: {redact(e)[:120]}")
    if done is None:
        raise RuntimeError("YouTube upload did not complete after retries.")

    data = _ig_json(done)
    video_id = data.get("id")
    if not video_id:
        raise RuntimeError(f"YouTube returned no video id: {redact(data)[:300]}")
    url = f"{URL_YOUTUBE}/shorts/{video_id}"
    actual = (data.get("status") or {}).get("privacyStatus")
    log(f"[YouTube] SUCCESS - Short ID {video_id} (privacy: {actual or 'unknown'})")
    log(f"[YouTube] {url}")
    return video_id, url


def youtube_after_instagram(script, entry, history, summary, video_path=None):
    if not AUTO_PUBLISH_YT or PUBLISH_BLOCKED:
        summary["youtube_status"] = "disabled"
        log("7. YouTube Shorts skipped (AUTO_PUBLISH_YT is not true).")
        return
    log("7. Publishing to YouTube Shorts...")
    target = video_path or FINAL_VIDEO
    try:
        try:
            video_id, url = publish_to_youtube(target, script)
        except Exception as e1:
            if W > 720 and target == FINAL_VIDEO and not _is_auth_error(e1):
                log(f"[YouTube] 1080p60 upload failed ({redact(e1)[:120]}); retrying once at 720p60...")
                if not os.path.exists(FINAL_VIDEO_720):
                    downscale_to_720p60(FINAL_VIDEO, FINAL_VIDEO_720)
                video_id, url = publish_to_youtube(FINAL_VIDEO_720, script)
                summary["yt_fallback_720p"] = True
            else:
                raise
        summary.update(youtube_status="published", yt_video_id=video_id, yt_url=url)
        entry["yt_id"] = video_id
        save_history(history)
    except Exception as e:
        if summary.get("youtube_status") != "published":
            summary["youtube_status"] = "failed"
        warn(f"YouTube Shorts step failed (Instagram publish is unaffected): {redact(e)[:500]}")
        if os.getenv("GITHUB_ACTIONS"):
            print("::warning title=YouTube Shorts::YouTube step failed - see the log above.", flush=True)


# ==========================================================================================
# 14. MAIN PIPELINE
# ==========================================================================================
def record_history(history, script, concept, archetype, asset_ids, status, ig_media_id=None, permalink=None):
    """Appends a lean schema-v4 entry (no bloated timestamps/URLs/duplication)."""
    entry = {
        "title": script["topic_title"],
        "slug": script["core_subject_slug"],
        "subject": script["canonical_subject"],
        "phenomenon": script["phenomenon"][:160],
        "archetype": archetype[:80],
    }
    if ig_media_id:
        entry["ig_id"] = str(ig_media_id)
    history.setdefault("entries", []).append(entry)
    history.setdefault("media_ids", []).extend(asset_ids)
    return entry


def write_manifest(stage, **parts):
    data = {
        "stage": stage,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **parts,
        "warnings": WARNINGS,
    }
    atomic_write_json(MANIFEST_FILE, safe_json(data))


def check_tools():
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found on PATH")
    p = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30)
    for f in ("ass", "zoompan", "silencedetect", "loudnorm", "sidechaincompress", "geq", "xfade", "overlay"):
        if not re.search(rf"\s{f}\s", p.stdout):
            raise RuntimeError(f"ffmpeg is missing the '{f}' filter")


def main():
    t0 = time.time()
    summary = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "published": False,
        "publish_status": "not_attempted",
        "dry_run": not AUTO_PUBLISH_IG,
    }
    for p in (FINAL_VIDEO, FINAL_VIDEO_720, PARTIAL_VIDEO):
        if os.path.exists(p):
            os.remove(p)
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    try:
        check_tools()
        if _dropped:
            warn(f"IMAGE_SCENES indices {_dropped} are >= REEL_SCENES ({NUM_SCENES}) and were ignored.")
        history = load_history()
        host_src = resolve_host_assets()
        log(
            f"Space Reels v7 | {W}x{H}@{FPS}fps | history={len(history['entries'])} topics, "
            f"{len(history['media_ids'])} media | host_pip={host_src['has_pip']} finale={host_src['has_finale']}"
        )

        if AUTO_PUBLISH_IG:
            preflight_instagram()
            if AUTO_PUBLISH_YT:
                preflight_youtube()
        else:
            log("AUTO_PUBLISH_IG=false -> DRY RUN (render only; nothing is uploaded).")

        log("1. Gathering live astronomy & space trends...")
        signals = gather_signals()

        log("2. Selecting unique viral astronomy topic & storyboard...")
        discover_models()
        script, concept, archetype = build_script(history, signals)
        scenes = script["scenes"]
        summary.update(topic=script["topic_title"], canonical_subject=script["canonical_subject"])
        log(f"   Topic: {script['topic_title']}  |  hook: {script['on_screen_hook']}")
        atomic_write_json(STORYBOARD_FILE, safe_json({"script": script, "concept": concept, "archetype": archetype}))
        write_manifest("storyboard", topic=script["topic_title"], sources=script.get("sources"), scenes=scenes)

        log("3. Voice-over + RMS lip-sync envelope...")
        voices = resolve_voices()
        voice_wav, spans, voice_used, seg_info = synthesize_scene_audio(scenes, voices)
        voice_wav, spans, _ = fit_narration_duration(voice_wav, spans)
        speech_len = spans[-1][1]
        if not (MIN_REEL_SECONDS <= speech_len + TAIL_SECONDS <= MAX_REEL_SECONDS):
            raise RuntimeError(f"Narration length {speech_len + TAIL_SECONDS:.1f}s is outside 20-40s.")
        _, quiet = check_scene_levels(voice_wav, spans)
        if quiet:
            raise RuntimeError(f"Scene(s) far quieter than the rest: {quiet}")
        timeline = build_timeline(spans)
        lipsync_states = compute_lipsync_states(voice_wav, timeline, FPS)
        open_pct = 100.0 * sum(lipsync_states) / max(1, len(lipsync_states))
        log(
            f"   Total {timeline['total']:.2f}s ({len(scenes)} scenes, voice {voice_used}, "
            f"lip-sync open={open_pct:.0f}%)"
        )

        log("4. Selecting real space visuals...")
        host_assets = prepare_host_assets(host_src, TEMP_DIR) if (host_src["has_pip"] or host_src["has_finale"]) else None
        use_finale = bool(host_assets and host_assets.get("has_finale"))
        clips = select_scene_media(scenes, timeline, history, TEMP_DIR, use_host_finale=use_finale)
        write_manifest(
            "media",
            topic=script["topic_title"],
            voice=voice_used,
            timeline=timeline,
            scenes=scenes,
            assets=[{k: v for k, v in c.items() if k not in ("path",)} | {"scene": i + 1} for i, c in enumerate(clips)],
            tts_segments=seg_info,
        )

        log(f"5. Rendering {W}x{H} @ {FPS}fps (xfade + host avatar + kinetic captions)...")
        ass_path = build_ass(
            scenes, timeline, script["on_screen_hook"],
            os.path.join(TEMP_DIR, "captions.ass"),
            has_host_pip=bool(host_assets and host_assets.get("has_pip")),
        )
        norm = []
        acc_frame = 0
        for i, c in enumerate(clips):
            pad = TRANSITION_FRAMES if i < len(clips) - 1 else 0
            norm.append(
                render_scene(
                    i, c, scenes[i], timeline["frames"][i] + pad,
                    TEMP_DIR, host_assets=host_assets, lipsync_states=lipsync_states, start_frame=acc_frame,
                )
            )
            acc_frame += timeline["frames"][i]

        music = pick_music()
        # Subtle transition whoosh accents on hook, mid-rehook, and finale transition
        cuts = timeline["cuts"]
        sfx_times = [0.02]
        if len(cuts) >= 5:
            sfx_times.append(cuts[len(cuts) // 2])
        if len(cuts) >= 3:
            sfx_times.append(cuts[-2])
        mix = mix_audio(voice_wav, timeline["total"], os.path.join(TEMP_DIR, "mix.wav"), music, sfx_times=sfx_times)
        gaps = audio_gaps_in_narration(mix, spans[0][0], spans[-1][1])
        if gaps:
            raise RuntimeError(f"Mixed audio has gaps inside narration: {gaps}")
        assemble_reel(
            norm, mix, ass_path, timeline, PARTIAL_VIDEO, TEMP_DIR,
            host_assets=host_assets, lipsync_states=lipsync_states, has_host_finale=use_finale,
        )
        props = validate_output(PARTIAL_VIDEO, timeline)
        os.replace(PARTIAL_VIDEO, FINAL_VIDEO)
        props["size_mb"] = round(os.path.getsize(FINAL_VIDEO) / 1048576, 2)
        log(
            f"   Rendered {FINAL_VIDEO}: {props['width']}x{props['height']}@{FPS}fps {props['video_seconds']}s, "
            f"{props['size_mb']} MB, music={'yes' if music else 'no'}"
        )
        summary.update(
            output=props,
            voice=voice_used,
            music=music,
            scenes=len(scenes),
            assets=[
                {
                    "scene": i + 1,
                    "kind": c["kind"],
                    "id": c["id"],
                    "source": c.get("source"),
                    "url": c.get("url", ""),
                    "score": c.get("score"),
                }
                for i, c in enumerate(clips)
            ],
        )

        asset_ids = [c["id"] for c in clips if c["kind"] not in ("diagram", "host_finale")]
        if should_publish():
            dup = find_duplicate(script, load_history())
            if dup:
                raise RuntimeError(f"Final duplicate check failed before publish: clashes with {dup}")
            log("6. Publishing to Instagram (1080p60; one-shot 720p60 fallback if needed)...")
            summary["publish_status"] = "attempted"
            upload_path = FINAL_VIDEO
            try:
                media_id, permalink = publish_to_instagram(upload_path, script["instagram_caption"])
            except Exception as ig_err:
                if W > 720 and not _is_auth_error(ig_err):
                    log(f"[Instagram] 1080p60 upload failed ({redact(ig_err)[:140]}); downscaling once to 720p60 and retrying...")
                    downscale_to_720p60(FINAL_VIDEO, FINAL_VIDEO_720)
                    upload_path = FINAL_VIDEO_720
                    summary["ig_fallback_720p"] = True
                    media_id, permalink = publish_to_instagram(upload_path, script["instagram_caption"])
                else:
                    raise
            summary.update(published=True, publish_status="published", ig_media_id=media_id, permalink=permalink)
            history = load_history()
            entry = record_history(history, script, concept, archetype, asset_ids, "published", media_id, permalink)
            save_history(history)
            log("Memory saved to history.json.")
            youtube_after_instagram(script, entry, history, summary, video_path=upload_path)
        else:
            summary["publish_status"] = "dry_run"
            log("6. Dry run - nothing uploaded.")
            if HISTORY_RECORD_DRY_RUN:
                history = load_history()
                record_history(history, script, concept, archetype, asset_ids, "dry_run")
                save_history(history)
                log("   Dry-run topic recorded in history.json.")
        write_manifest("done", topic=script["topic_title"], timeline=timeline, output=props, publish=summary["publish_status"])
        summary["status"] = "ok"
        return 0
    except Exception as e:
        summary["status"] = "failed"
        summary["error"] = redact(str(e))[:1200]
        log(f"FAILED: {redact(e)}")
        if os.path.exists(PARTIAL_VIDEO):
            os.remove(PARTIAL_VIDEO)
        return 1
    finally:
        summary["seconds_elapsed"] = round(time.time() - t0, 1)
        summary["warnings"] = WARNINGS
        try:
            atomic_write_json(SUMMARY_FILE, safe_json(summary))
        except Exception as e:
            log(f"could not write {SUMMARY_FILE}: {e}")
        if not KEEP_TEMP and summary.get("status") == "ok":
            shutil.rmtree(TEMP_DIR, ignore_errors=True)
        log(f"Done ({summary.get('status')}) in {time.time() - t0:.0f}s")


# ==========================================================================================
# 15. OFFLINE SELF-TEST (python agent.py --self-test)
# ==========================================================================================
def _synthetic_tts(text, voice, out_path, internal_gap=0.0):
    dur = max(0.8, len(text.split()) / 2.7)
    expr = "0.35*sin(2*PI*180*t)*(0.55+0.45*sin(2*PI*4*t))+0.15*sin(2*PI*360*t)"
    if internal_gap:
        mid = dur / 2
        expr = f"if(between(t\\,{mid:.2f}\\,{mid + internal_gap:.2f})\\,0\\,{expr.replace(',', chr(92) + ',')})"
    run_cmd(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         "anullsrc=r=24000:cl=mono:d=0.25", "-f", "lavfi", "-i",
         f"aevalsrc='{expr}':s=24000:d={dur:.2f}", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono:d=0.3",
         "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]", "-map", "[a]", "-c:a", "libmp3lame",
         "-b:a", "64k", out_path],
        what="synthetic tts",
    )


def _demo_script(n):
    scenes = []
    for i in range(n):
        scenes.append({
            "narration": f"Mercury का iron core धीरे धीरे ठंडा होकर सिकुड़ रहा है {i}",
            "caption_en": f"Mercury's iron core is cooling {i}",
            "purpose": "fact",
            "fact_ref": "fact 1",
            "subject": "Mercury",
            "visual_concept": "Mercury globe with cliffs",
            "visual_keywords": ["mercury", "planet", "cliffs"],
            "search_queries": ["mercury planet", "mercury cliffs"],
            "media": "image" if i in IMAGE_SCENES else "video",
        })
    return {
        "topic_title": "Mercury is shrinking",
        "core_subject_slug": "mercury-shrinking",
        "canonical_subject": "mercury",
        "phenomenon": "planet shrinking as iron core cools",
        "key_entities": ["Mercury", "MESSENGER"],
        "on_screen_hook": "THIS PLANET IS SHRINKING",
        "instagram_caption": (
            "Mercury sikud raha hai!\n\n"
            "Core cooling = shrinking planet\n\n"
            "Kya Earth bhi?\n\n"
            "#space #science #mercury #astronomy #planets"
        ),
        "scenes": scenes,
    }


def run_self_tests():
    import unittest
    import tempfile

    global TTS_ENGINE, PUBLISH_BLOCKED, AUTO_PUBLISH_IG, TEMP_DIR
    PUBLISH_BLOCKED = True
    here = os.getcwd()
    tmp = tempfile.mkdtemp(prefix="reel_selftest_")
    os.chdir(tmp)
    TEMP_DIR = os.path.join(tmp, "temp_clips")
    os.makedirs(TEMP_DIR, exist_ok=True)
    has_ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))

    class T(unittest.TestCase):
        def test_01_default_voice_is_william(self):
            global TTS_ENGINE
            TTS_ENGINE = _synthetic_tts
            self.assertEqual(DEFAULT_VOICE, "en-AU-WilliamMultilingualNeural")
            self.assertEqual(resolve_voices()[0], "en-AU-WilliamMultilingualNeural")

        def test_02_history_v4_migration_and_smart_dedupe(self):
            h = {
                "schema_version": 3,
                "topics": [
                    "Mercury Is Shrinking Right Now",
                    "JWST Discovers First Moons Outside Our Solar System",
                    "Second-by-Second: Free-Falling Into Jupiter's Liquid Metallic Core",
                ],
                "core_subjects": ["mercury-shrinking", "jwst-exomoons", "falling-into-jupiter-core"],
                "entries": [
                    {"title": "Mercury Is Shrinking Right Now", "slug": "mercury-shrinking", "asset_ids": ["nasa_123"]},
                ],
                "media_ids": ["pixabay_1"],
            }
            migrate_history(h)
            self.assertEqual(h["schema_version"], 4)
            self.assertNotIn("topics", h)
            self.assertIn("nasa_123", h["media_ids"])
            # Hindi duplicate of Mercury MUST be caught
            self.assertTrue(
                find_duplicate(
                    {"topic_title": "बुध ग्रह का रहस्य", "core_subject_slug": "budh-secret", "canonical_subject": "बुध"},
                    h,
                )
            )
            # Completely different JWST discovery MUST NOT false-positive!
            self.assertIsNone(
                find_duplicate(
                    {
                        "topic_title": "JWST Reveals Star-Forming Pillars Inside Orion Nebula",
                        "core_subject_slug": "jwst-orion-nebula-pillars",
                        "canonical_subject": "orion nebula",
                        "phenomenon": "infrared observation of young protostars in Orion Nebula",
                    },
                    h,
                )
            )
            # Io (Jupiter's moon) vs Jupiter core free-fall MUST NOT false-positive!
            self.assertIsNone(
                find_duplicate(
                    {
                        "topic_title": "Io: Jupiter's Volcanic Moon Covered in Molten Lava",
                        "core_subject_slug": "io-volcanic-lava-moon",
                        "canonical_subject": "io",
                        "phenomenon": "tidal heating creating 400 active volcanoes on Io",
                    },
                    h,
                )
            )
            # Digest must be compact plain text (no JSON keys / timestamps)
            dig = history_digest(h)
            self.assertIn("Mercury Is Shrinking", dig)
            self.assertNotIn("schema_version", dig)

        def test_03_no_hardcoded_fallback_and_uniqueness_retry(self):
            global GEMINI_EXHAUSTED, GEMINI_KEYS, GEMINI_MODELS, _send_gemini, LOCKED_COMBO
            self.assertFalse("make_local_fallback_script" in globals())
            orig_keys, orig_models = GEMINI_KEYS, GEMINI_MODELS
            orig_send, orig_locked, orig_exh = _send_gemini, LOCKED_COMBO, GEMINI_EXHAUSTED
            prompts = []
            try:
                GEMINI_KEYS = ["key1"]
                GEMINI_MODELS = ["m1"]
                FAILED_COMBOS.clear()
                DEAD_MODELS.clear()
                LOCKED_COMBO = None
                GEMINI_EXHAUSTED = False
                h = _empty_history()
                h["entries"] = [{"title": "Mercury is shrinking", "slug": "mercury-shrinking", "subject": "mercury", "phenomenon": "iron core cooling"}]

                def fake_send(model, key, prompt, json_mode=True, timeout=150):
                    prompts.append(prompt)
                    d = _demo_script(NUM_SCENES)
                    if len(prompts) == 1:
                        # First attempt returns a duplicate (Mercury)
                        return {"candidates": [{"content": {"parts": [{"text": json.dumps(d)}]}}]}
                    # Second attempt returns a fresh astronomy topic (Europa)
                    d["topic_title"] = "Europa's Hidden Subsurface Ocean"
                    d["core_subject_slug"] = "europa-subsurface-ocean"
                    d["canonical_subject"] = "europa"
                    d["phenomenon"] = "tidal heating beneath Europa ice shell"
                    d["on_screen_hook"] = "ALIEN OCEAN UNDER ICE"
                    d["anchor"] = "YT0"
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps(d)}]}}]}

                _send_gemini = fake_send
                signals = {
                    "instagram": [],
                    "youtube": [{"title": "Europa Ocean Discovery", "channel": "Astrum", "views": 500000, "url": "https://www.youtube.com/watch?v=eu1"}],
                    "headlines": [],
                    "hn": [],
                }
                clean, concept, _ = build_script(h, signals)
                self.assertEqual(len(prompts), 2)
                self.assertIn("NO TOPICS FROM THIS LIST", prompts[1])
                self.assertIn("Mercury is shrinking", prompts[1])
                self.assertEqual(clean["canonical_subject"], "europa")
            finally:
                GEMINI_KEYS, GEMINI_MODELS = orig_keys, orig_models
                _send_gemini, LOCKED_COMBO, GEMINI_EXHAUSTED = orig_send, orig_locked, orig_exh

        def test_04_stock_video_scoring_passes_pixabay_and_pexels(self):
            _SEARCH_CACHE.clear()
            orig_sources = dict(SOURCES)
            try:
                SOURCES["nasa"] = (lambda q, k: [], lambda c: [])
                SOURCES["pexels"] = (lambda q, k: [], lambda c: [])
                SOURCES["pixabay"] = (
                    lambda q, k, p=1: [{
                        "source": "pixabay",
                        "id": "pixabay_9991",
                        "kind": "video",
                        "title": "",
                        "description": "",
                        "tags": "galaxy, stars, universe",
                        "slug": "galaxy stars cosmos",
                        "duration": 12,
                        "raw": {},
                        "page": "",
                    }] if q == "galaxy" else [],
                    lambda c: [],
                )
                scene = {
                    "index": 0,
                    "subject": "Bootes Void",
                    "visual_keywords": ["bootes void", "space", "cosmos"],
                    "search_queries": ["bootes void"],
                    "visual_concept": "Deep space galaxies",
                    "caption_en": "330 million light-years of nothing",
                }
                ranked = rank_fallback_candidates(scene, "video", set(), "scene", "bootes void galaxy")
                self.assertTrue(len(ranked) >= 1 and ranked[0]["id"] == "pixabay_9991")
                # Vertical clip must beat landscape clip on equal topical match
                t_sc = scene_terms({"subject": "Jupiter", "visual_keywords": ["jupiter", "planet"], "search_queries": ["jupiter"], "visual_concept": "Jupiter planet", "caption_en": "Jupiter storm"})
                sc_land, _ = score_candidate({"source": "pixabay", "kind": "video", "title": "Jupiter planet", "tags": "jupiter", "slug": "jupiter", "w": 1920, "h": 1080}, t_sc)
                sc_vert, _ = score_candidate({"source": "pixabay", "kind": "video", "title": "Jupiter planet", "tags": "jupiter", "slug": "jupiter", "w": 1080, "h": 1920}, t_sc)
                self.assertGreater(sc_vert, sc_land + 1.5)
            finally:
                SOURCES.clear()
                SOURCES.update(orig_sources)
                _SEARCH_CACHE.clear()

        def test_05_gemini_key_and_model_failover(self):
            global GEMINI_EXHAUSTED, GEMINI_KEYS, GEMINI_MODELS, _send_gemini, LOCKED_COMBO
            orig_keys, orig_models = GEMINI_KEYS, GEMINI_MODELS
            orig_send, orig_locked, orig_exh = _send_gemini, LOCKED_COMBO, GEMINI_EXHAUSTED
            calls = []
            try:
                GEMINI_KEYS = ["key1", "key2"]
                GEMINI_MODELS = ["m1", "m2"]
                FAILED_COMBOS.clear()
                DEAD_MODELS.clear()
                LOCKED_COMBO = None
                GEMINI_EXHAUSTED = False

                def fake_send(model, key, prompt, json_mode=True, timeout=150):
                    calls.append((model, key))
                    if len(calls) < 3:
                        raise GeminiHTTPError(429, "quota exceeded")
                    return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

                _send_gemini = fake_send
                out = call_gemini_json("{}")
                self.assertEqual(out, {"ok": True})
                self.assertEqual(len(calls), 3)
            finally:
                GEMINI_KEYS, GEMINI_MODELS = orig_keys, orig_models
                _send_gemini, LOCKED_COMBO, GEMINI_EXHAUSTED = orig_send, orig_locked, orig_exh

        def test_06_storyboard_padding_does_not_repeat_narration(self):
            repaired, errs = check_script(_demo_script(NUM_SCENES - 1))
            self.assertEqual(errs, [])
            self.assertEqual(len(repaired["scenes"]), NUM_SCENES)
            self.assertNotEqual(repaired["scenes"][-1]["narration"], repaired["scenes"][-2]["narration"])

        def test_07_ig_and_yt_trend_anchors_and_space_filter(self):
            global GEMINI_EXHAUSTED, GEMINI_KEYS, GEMINI_MODELS, _send_gemini, LOCKED_COMBO
            self.assertFalse(is_valid_space_signal("Could You Have Two Hearts?"))
            self.assertFalse(is_valid_space_signal("We Investigated All the Underwater UFO Evidence"))
            self.assertTrue(is_valid_space_signal("JWST Spots New Exoplanet Atmosphere"))
            orig_keys, orig_models = GEMINI_KEYS, GEMINI_MODELS
            orig_send, orig_locked, orig_exh = _send_gemini, LOCKED_COMBO, GEMINI_EXHAUSTED
            seen_prompts = []
            try:
                GEMINI_KEYS = ["key1"]
                GEMINI_MODELS = ["m1"]
                FAILED_COMBOS.clear()
                DEAD_MODELS.clear()
                LOCKED_COMBO = None
                GEMINI_EXHAUSTED = False

                def fake_send(model, key, prompt, json_mode=True, timeout=150):
                    seen_prompts.append(prompt)
                    demo = _demo_script(NUM_SCENES)
                    demo["anchor"] = "IG0"
                    return {"candidates": [{"content": {"parts": [{"text": json.dumps(demo)}]}}]}

                _send_gemini = fake_send
                signals = {
                    "instagram": [{
                        "hook_caption": "Mercury is shrinking faster than scientists thought",
                        "hashtag": "#space",
                        "media_type": "VIDEO",
                        "engagement": 45000,
                        "permalink": "https://www.instagram.com/reel/demo123/",
                    }],
                    "youtube": [{
                        "title": "JWST Just Spotted Something Impossible",
                        "channel": "Astrum",
                        "views": 900000,
                        "url": "https://www.youtube.com/watch?v=demo456",
                    }],
                    "headlines": [],
                    "hn": [],
                }
                script, concept, _ = build_script(_empty_history(), signals)
                self.assertIn("[IG SPACE]", seen_prompts[0])
                self.assertIn("[YT SPACE]", seen_prompts[0])
                self.assertTrue(concept["anchor"].startswith("IG0:"))
                self.assertIn("https://www.instagram.com/reel/demo123/", script["sources"])
            finally:
                GEMINI_KEYS, GEMINI_MODELS = orig_keys, orig_models
                _send_gemini, LOCKED_COMBO, GEMINI_EXHAUSTED = orig_send, orig_locked, orig_exh

        @unittest.skipUnless(has_ffmpeg, "ffmpeg/ffprobe not installed in this environment")
        def test_08_60fps_host_lipsync_and_render_pipeline(self):
            global TTS_ENGINE
            TTS_ENGINE = _synthetic_tts
            clean, _ = check_script(_demo_script(NUM_SCENES))
            wavp, spans, voice, _ = synthesize_scene_audio(clean["scenes"], ["en-AU-WilliamMultilingualNeural"], TEMP_DIR)
            self.assertEqual(voice, "en-AU-WilliamMultilingualNeural")
            tl = build_timeline(spans)
            lipsync = compute_lipsync_states(wavp, tl, FPS)
            self.assertEqual(len(lipsync), tl["total_frames"])
            # Must be strictly closed (0) during the silent end tail!
            tail_frames = int(TAIL_SECONDS * FPS) - 4
            self.assertTrue(all(st == 0 for st in lipsync[-tail_frames:]), "Host mouth must stay closed in end pause!")
            # Must open during active speech!
            self.assertGreater(sum(lipsync), FPS * 2)

            host_src = resolve_host_assets([here])
            host_assets = prepare_host_assets(host_src, TEMP_DIR) if (host_src["has_pip"] or host_src["has_finale"]) else None
            use_finale = bool(host_assets and host_assets.get("has_finale"))

            scenes = clean["scenes"]
            vid_land = os.path.join(TEMP_DIR, "src_land.mp4")
            img = os.path.join(TEMP_DIR, "src.jpg")
            run_cmd(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                     "testsrc2=s=1280x720:r=30:d=6", "-pix_fmt", "yuv420p", vid_land])
            run_cmd(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                     "testsrc2=s=1600x1000:d=1", "-frames:v", "1", img])
            clips = []
            for i, s in enumerate(scenes):
                if use_finale and i == len(scenes) - 1:
                    clips.append({"kind": "host_finale", "id": "host_finale_bg", "w": W, "h": H})
                elif s["media"] == "video":
                    info = probe_media(vid_land)
                    clips.append({"kind": "video", "path": vid_land, "duration": info["duration"], "w": info["width"],
                                  "h": info["height"], "id": f"t{i}"})
                else:
                    clips.append({"kind": "image", "path": img, "w": 1600, "h": 1000, "id": f"t{i}"})
                s["render_kind"] = clips[-1]["kind"]
            ass = build_ass(
                scenes, tl, clean["on_screen_hook"], os.path.join(TEMP_DIR, "captions.ass"),
                has_host_pip=bool(host_assets and host_assets.get("has_pip")),
            )
            norm = []
            acc_f = 0
            for i, c in enumerate(clips):
                pad = TRANSITION_FRAMES if i < len(clips) - 1 else 0
                norm.append(
                    render_scene(
                        i, c, scenes[i], tl["frames"][i] + pad, TEMP_DIR,
                        host_assets=host_assets, lipsync_states=lipsync, start_frame=acc_f,
                    )
                )
                acc_f += tl["frames"][i]
            mix = mix_audio(wavp, tl["total"], os.path.join(TEMP_DIR, "mix.wav"), None, sfx_times=[0.02, tl["cuts"][-2]])
            out = os.path.join(tmp, "reel_v.mp4")
            assemble_reel(
                norm, mix, ass, tl, out, TEMP_DIR,
                host_assets=host_assets, lipsync_states=lipsync, has_host_finale=use_finale,
            )
            props = validate_output(out, tl, TEMP_DIR)
            self.assertEqual((props["width"], props["height"]), (W, H))
            self.assertEqual(props["fps"], "60/1")
            self.assertEqual(props["vcodec"], "h264")
            self.assertEqual(props["acodec"], "aac")
            # Verify one-shot 720p60 upload fallback downscaler produces valid 720x1280@60fps
            out_720 = os.path.join(tmp, "reel_720.mp4")
            downscale_to_720p60(out, out_720)
            p720 = probe_streams(out_720)
            vs720 = [s for s in p720.get("streams", []) if s.get("codec_type") == "video"][0]
            self.assertEqual((vs720["width"], vs720["height"]), (720, 1280))
            self.assertEqual(vs720["avg_frame_rate"], "60/1")
            self.assertEqual(vs720["pix_fmt"], "yuv420p")

    os.chdir(here)
    os.chdir(tmp)
    suite = unittest.TestLoader().loadTestsFromTestCase(T)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    os.chdir(here)
    if res.wasSuccessful():
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print(f"self-test workdir kept: {tmp}")
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(run_self_tests())
    sys.exit(main())