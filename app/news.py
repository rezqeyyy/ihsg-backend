"""Indonesian market news from public RSS feeds (headline, link, source, time).

Only the headline, a short summary, the source name and the link are shown; readers open the article
on the publisher's site. Feeds are fetched by the backend (no browser CORS problems), filtered to
market-related headlines, tagged by topic and headline tone, de-duplicated and cached.

Configure feeds with IHSG_NEWS_FEEDS="Name|https://...;Name|https://..." (default list below).
"""
from __future__ import annotations

import html
import os
import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

WIB = timezone(timedelta(hours=7))
CACHE_SECONDS = int(os.environ.get("IHSG_NEWS_CACHE_SECONDS", "900"))
TIMEOUT = 8
MAX_BYTES = 3_000_000

_GN = "https://news.google.com/rss/search?hl=id&gl=ID&ceid=ID:id&q="
DEFAULT_FEEDS = [
    ("Google News · IHSG", _GN + "IHSG+when:7d"),
    ("Google News · Bursa", _GN + "%22Bursa+Efek+Indonesia%22+OR+%22saham%22+OR+%22rupiah%22+when:7d"),
    ("CNBC Indonesia", "https://www.cnbcindonesia.com/market/rss"),
    ("ANTARA", "https://www.antaranews.com/rss/ekonomi-bursa.xml"),
]
# feeds that are market sections already: every item is kept
_MARKET_FEEDS = {"CNBC Indonesia", "ANTARA"}


def feeds() -> list[tuple[str, str]]:
    raw = os.environ.get("IHSG_NEWS_FEEDS", "").strip()
    if not raw:
        return DEFAULT_FEEDS
    out = []
    for part in raw.split(";"):
        if "|" in part:
            n, u = part.split("|", 1)
            if u.strip().startswith(("http://", "https://")):
                out.append((n.strip(), u.strip()))
    return out or DEFAULT_FEEDS


# ------------------------------------------------------------------ tagging
TOPICS = {
    "ihsg": r"\bihsg\b|indeks harga saham gabungan|\bbei\b|bursa efek indonesia|\bidx\b|lq45",
    "rupiah": r"\brupiah\b|\bkurs\b|dolar as|\busd\b",
    "asia": r"nikkei|kospi|hang seng|shanghai|bursa asia|saham asia|straits times",
    "global": r"wall street|dow jones|nasdaq|s&p ?500|the fed|\bfed\b|bursa as\b|saham as\b|eido",
    "rates": r"bank indonesia|\bbi rate\b|bi-rate|suku bunga|inflasi|\brdg\b",
    "foreign": r"\basing\b|net (?:sell|buy)|jual bersih|beli bersih|foreign|msci|ftse",
    "stocks": r"\bemiten\b|\bipo\b|dividen|\blaba\b|\btbk\b|right issue|buyback|saham [a-z]{4}\b",
}
_TOPIC_RE = {k: re.compile(v, re.I) for k, v in TOPICS.items()}
_UP = re.compile(r"menguat|\bnaik\b|melonjak|melesat|rebound|\bhijau\b|positif|\breli\b|rally|rekor tertinggi|terbang|menanjak|bangkit", re.I)
_DOWN = re.compile(r"melemah|\bturun\b|anjlok|merosot|jeblok|\bmerah\b|negatif|tertekan|koreksi|ambruk|longsor|terjun|rontok|terkapar|ambles", re.I)


def tag(title: str, summary: str) -> tuple[list[str], str]:
    text = f"{title} {summary}"
    topics = [k for k, rx in _TOPIC_RE.items() if rx.search(text)]
    up, down = len(_UP.findall(title)), len(_DOWN.findall(title))
    tone = "up" if up > down else "down" if down > up else "flat"
    return topics, tone


# ------------------------------------------------------------------ parsing
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _clean(s: str | None, n: int | None = None) -> str:
    s = _WS.sub(" ", html.unescape(_TAG.sub(" ", s or ""))).strip()
    if n and len(s) > n:
        s = s[: n - 1].rsplit(" ", 1)[0] + "…"
    return s


def _date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = parsedate_to_datetime(s.strip())
    except Exception:
        try:
            d = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
        except Exception:
            return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=WIB)
    return d.astimezone(WIB)


def parse(xml: bytes, feed_name: str) -> list[dict]:
    root = ET.fromstring(xml)
    items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
    out = []
    for it in items:
        g = lambda tag: it.findtext(tag) or it.findtext("{http://www.w3.org/2005/Atom}" + tag)
        title = _clean(g("title"))
        link = (g("link") or "").strip()
        if not link:
            le = it.find("{http://www.w3.org/2005/Atom}link")
            link = le.get("href", "") if le is not None else ""
        if not title or not link.startswith(("http://", "https://")):
            continue
        src = _clean(it.findtext("source")) or feed_name
        # Google News titles end with " - Publisher"
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3].strip()
        summary = _clean(g("description") or g("summary"), 240)
        if summary.startswith(title[:40]):   # Google News repeats the title in the description
            summary = ""
        pub = _date(g("pubDate") or g("published") or g("updated"))
        out.append({"title": title, "link": link, "source": src, "feed": feed_name,
                    "published": pub.isoformat() if pub else None, "summary": summary})
    return out


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (IHSG Opening Estimator; research)",
                                               "Accept": "application/rss+xml, application/xml, text/xml"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read(MAX_BYTES)


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()[:90]


# ------------------------------------------------------------------ cache + public API
_lock = threading.Lock()
_cache: dict = {"at": 0.0, "data": None}


def collect(fetch=_fetch) -> dict:
    items, status = [], []
    for name, url in feeds():
        try:
            got = parse(fetch(url), name)
            keep = []
            for x in got:
                topics, tone = tag(x["title"], x["summary"])
                if topics or name in _MARKET_FEEDS:
                    keep.append({**x, "topics": topics, "tone": tone})
            items += keep
            status.append({"name": name, "ok": True, "count": len(keep)})
        except Exception as e:
            status.append({"name": name, "ok": False, "count": 0, "error": f"{type(e).__name__}: {str(e)[:120]}"})
    seen, uniq = set(), []
    for x in sorted(items, key=lambda x: x["published"] or "", reverse=True):
        k = _norm(x["title"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(x)
    return {"items": uniq, "sources": status, "fetched_at": datetime.now(WIB).isoformat(timespec="seconds")}


def get(limit: int = 30, since: str | None = None, until: str | None = None, topic: str | None = None,
        force: bool = False) -> dict:
    with _lock:
        if force or _cache["data"] is None or time.time() - _cache["at"] > CACHE_SECONDS:
            data = collect()
            # keep the previous list if every feed failed this time
            if data["items"] or _cache["data"] is None:
                _cache.update(at=time.time(), data=data)
            else:
                _cache["data"] = {**_cache["data"], "sources": data["sources"]}
        data = _cache["data"]
    items = data["items"]
    lo, hi = _date(since) if since else None, _date(until) if until else None
    if lo or hi:
        def inside(x):
            d = _date(x["published"]) if x["published"] else None
            return d is not None and (lo is None or d >= lo) and (hi is None or d <= hi)
        items = [x for x in items if inside(x)]
    if topic:
        items = [x for x in items if topic in x["topics"]]
    counts = {k: sum(1 for x in data["items"] if k in x["topics"]) for k in TOPICS}
    return {"items": items[: max(1, min(limit, 100))], "total": len(items), "topics": counts,
            "sources": data["sources"], "fetched_at": data["fetched_at"]}
