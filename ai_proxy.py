from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
import asyncio, hashlib, json, os, re, time
import httpx

APP_START_TS = time.time()
IST = timezone(timedelta(hours=5, minutes=30))

app = FastAPI(title="ExamAura Super AI Proxy (v23 - Anti-Hallucination + India News RSS + Thinking)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Smart in-memory TTL cache (short TTL for live news, longer for static study queries)
AI_CACHE: dict[str, tuple[float, dict]] = {}
MAX_CACHE_ITEMS = 250


class AskReq(BaseModel):
    prompt: str
    system: str = ""
    model: str = "gemini-3.5-flash-lite"
    history: list = []
    mode: str = "tutor"
    force_web: bool = False
    image_data_url: str = ""
    file_data_url: str = ""
    file_name: str = ""
    file_text: str = ""


BANGLISH_RE = re.compile(
    r"\b(ki|kemon|keno|korte|koro|korbo|korche|korle|korbe|kotha|valo|bhalo|ache|achhe|"
    r"diche|dichhe|amar|tomar|apni|apnar|ekta|akta|thik|hoy|hobe|holo|hoyeche|hoiche|chilo|"
    r"parbo|parben|parbe|dekho|bolun|bolo|bolte|kivabe|kobe|kothay|jante|chai|pari|hoye|jao|"
    r"asho|ami|tui|tumi|sob|onek|khub|puro|shuru|shes|naki|ar|aro|ebong|kintu|tahole|mane|"
    r"bujhte|bujhi|bujhlam|dorkar|jokhon|tokhon|jeno|kono|ei|oi|ajker|ajke|aj|ekhon|akhon|"
    r"bortoman|khobor|taza|abohaowa|kaje|lagbe|dao|debo|dile|ager|diner|din|gotokal|kalke|"
    r"kal|porshu|jiteche|jitlo|jitbe|hereche|harlo|harbe|khelche|khela|kheleche|koto|kon|"
    r"kar|tar|amader|tomader|ke|na|hoyni|hoyegeche|porer|prothom|ditiyo|bangla|bharat|"
    r"sarkari|porikkha|uttorta|uttor|proshno|shudhu|sudhu|baki|ekdom|akdom|nije|vebe|bhebe)\b",
    re.I,
)

HINGLISH_RE = re.compile(
    r"\b(kya|kaise|kyun|kahan|kab|kaun|hai|hain|tha|thi|hoga|karna|karo|batao|bataiye|"
    r"samjhao|mujhe|mera|tera|aap|tum|bahut|accha|theek|chahiye|nahi|lekin|agar|toh|aaj|"
    r"kal|abhi|samajh|yaad|padhai|sawal|jawab|jeeta|jeeti|hara|khela|pichle)\b",
    re.I,
)

LIVE_WEB_RE = re.compile(
    r"\b(latest|current|today|yesterday|now|recent|breaking|live|2025|2026|2027|election|vote|poll|"
    r"cm|chief minister|pm|prime minister|president|governor|cabinet|minister|score|match|mache|"
    r"cricket|cricet|ipl|t20|odi|test match|football|world cup|olympics|medal|price|rate|repo rate|"
    r"gold|petrol|rupee|news|update|headline|who is|who won|current affairs|notification|vacancy|"
    r"admit card|result|cutoff|exam date|ssc|rrb|ntpc|upsc|wbpsc|budget|rbi|isro|drdo|nobel|award|"
    r"weather|kobe|ekhon|akhon|ajker|ajke|ager|diner|gotokal|kalke|bortoman|khobor|taza|abohaowa|"
    r"sarkari|modi|mamata|jiteche|jitlo|hereche|harlo|jeeta|series|winner|won)\b",
    re.I,
)

RECENT_TIME_RE = re.compile(
    r"\b(today|yesterday|now|latest|recent|breaking|live|ajker|ajke|ager\s+diner|gotokal|kalke|"
    r"porshu|ekhon|akhon|bortoman|taza|khobor|this week|last match|last night|aaj|kal|pichle|tonight)\b",
    re.I,
)

NEWS_RE = re.compile(
    r"\b(news|headline|breaking|current affairs|today|ajker|khobor|taza|election|update|match|mache|"
    r"cricket|cricet|score|ipl|t20|odi|budget|notification|result|winner|jiteche|jitlo|hereche)\b",
    re.I,
)

STALE_YEAR_RE = re.compile(r"\b(2019|2020|2021|2022|2023|2024)\b")


def now_ist() -> datetime:
    return datetime.now(IST)


def detect_lang(text: str) -> str:
    s = (text or "").strip()
    if re.search(r"[\u0980-\u09FF]", s):
        return "bn"
    if re.search(r"[\u0900-\u097F]", s):
        return "hi"
    bn_hits = len(BANGLISH_RE.findall(s))
    hi_hits = len(HINGLISH_RE.findall(s))
    if bn_hits >= 2 or (bn_hits >= 1 and len(s.split()) <= 6):
        return "bn_latn"
    if hi_hits >= 2 or (hi_hits >= 1 and len(s.split()) <= 5):
        return "hi_latn"
    return "en"


def clean_output(text: str) -> str:
    out = re.sub(r"^#{4,}\s*", "### ", text or "", flags=re.M)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def needs_live_web(text: str, force_web: bool = False, mode: str = "tutor") -> bool:
    if force_web or mode == "web":
        return True
    return bool(LIVE_WEB_RE.search(text or ""))


def parse_data_url(data_url: str):
    if not data_url:
        return None
    m = re.match(r"^data:([a-zA-Z0-9.+/-]+);base64,(.+)$", data_url.strip(), flags=re.S)
    if not m:
        return None
    return {"mimeType": m.group(1), "data": m.group(2)}


def extract_answer_text(data: dict) -> str:
    chunks = []
    for cand in (data or {}).get("candidates", []):
        for part in (cand.get("content") or {}).get("parts", []):
            if part.get("thought"):
                continue
            txt = part.get("text")
            if txt:
                chunks.append(txt)
    return "".join(chunks).strip()


def extract_grounding_sources(data: dict) -> list[dict]:
    out = []
    seen = set()
    for cand in (data or {}).get("candidates", []):
        gm = cand.get("groundingMetadata") or {}
        for ch in (gm.get("groundingChunks") or [])[:6]:
            w = ch.get("web") or {}
            ti = str(w.get("title") or "").strip()[:85]
            u = str(w.get("uri") or "").strip()
            if ti and u and u not in seen:
                seen.add(u)
                out.append({"title": ti, "url": u})
    return out


def parse_item_ts(date_str: str) -> float:
    s = (date_str or "").strip()
    if not s:
        return 0.0
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%d %b %Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            dt = datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            continue
    return 0.0


def cache_get(key: str):
    item = AI_CACHE.get(key)
    if not item:
        return None
    exp, val = item
    if time.time() > exp:
        AI_CACHE.pop(key, None)
        return None
    return val


def cache_set(key: str, val: dict, ttl_sec: int):
    if len(AI_CACHE) >= MAX_CACHE_ITEMS:
        oldest_key = min(AI_CACHE.items(), key=lambda kv: kv[1][0])[0]
        AI_CACHE.pop(oldest_key, None)
    AI_CACHE[key] = (time.time() + ttl_sec, val)


def parse_planner_json(raw: str, fallback_query: str, default_fresh: bool) -> dict:
    txt = (raw or "").strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        try:
            obj = json.loads(m.group(0))
            qs = [str(q).strip(" \"'`") for q in (obj.get("queries") or []) if str(q).strip()]
            qs = [q for q in qs if 3 <= len(q) <= 140][:2]
            if qs:
                return {
                    "queries": qs,
                    "needs_fresh": bool(obj.get("needs_fresh", default_fresh)),
                    "is_news": bool(obj.get("is_news", default_fresh)),
                }
        except Exception:
            pass
    lines = [ln.strip(" \"'`-*•1234567890.") for ln in txt.splitlines() if 3 <= len(ln.strip()) <= 140]
    qs = lines[:2] if lines else [fallback_query]
    return {"queries": qs, "needs_fresh": default_fresh, "is_news": default_fresh}


def build_fast_helper_models(req_model: str) -> list[str]:
    """Always include user's working model in planner/verifier so it never silently fails."""
    candidates = [
        (req_model or "").strip(),
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ]
    out = []
    for m in candidates:
        if m and m not in out:
            out.append(m)
    return out


def build_answer_model_chain(requested: str) -> list[str]:
    """Prefer full Flash (3.5/2.5) for deeper reasoning, seamlessly falling back to requested/lite models."""
    req = (requested or "").strip()
    candidates = [
        "gemini-3.5-flash",
        "gemini-2.5-flash",
        req,
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    out = []
    for m in candidates:
        if m and m not in out:
            out.append(m)
    return out


async def plan_search_queries(client: httpx.AsyncClient, raw_prompt: str, api_key: str, req_model: str, dt: datetime) -> dict:
    cleaned = re.sub(r"\s+", " ", (raw_prompt or "").strip())
    default_fresh = bool(RECENT_TIME_RE.search(cleaned)) or bool(NEWS_RE.search(cleaned))
    if not cleaned:
        return {"queries": [], "needs_fresh": False, "is_news": False}

    today_str = dt.strftime("%B %d, %Y")
    yest_str = (dt - timedelta(days=1)).strftime("%B %d, %Y")
    d2_str = (dt - timedelta(days=2)).strftime("%B %d, %Y")
    month_yr = dt.strftime("%B %Y")

    planner_prompt = (
        f"Current Date (IST): Today is {today_str}, Yesterday was {yest_str}, 2 days ago was {d2_str}.\n"
        f"User question (may be Banglish, Bangla, Hindi, Hinglish, or have typos):\n\"{cleaned[:280]}\"\n\n"
        f"Return ONLY valid JSON (no markdown):\n"
        f'{{"queries": ["query 1", "query 2"], "needs_fresh": true/false, "is_news": true/false}}\n'
        f"Rules:\n"
        f"- Fix all spelling typos ('cricet mache'->'cricket match', 'westbemgol'->'West Bengal').\n"
        f"- Query 1: Crisp English search query targeting the EXACT latest event/result with '{month_yr}' (e.g. 'India vs Sri Lanka latest match result {month_yr}').\n"
        f"- Query 2: Specific scorecard/headline query (e.g. 'India vs Sri Lanka 2nd T20I result scorecard {d2_str} {yest_str}').\n"
        f"- Keep each query 5 to 12 words."
    )

    for mdl in build_fast_helper_models(req_model):
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            r = await client.post(
                url,
                json={
                    "contents": [{"role": "user", "parts": [{"text": planner_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 150},
                },
                timeout=7.0,
            )
            if r.status_code == 200:
                txt = extract_answer_text(r.json())
                if txt:
                    return parse_planner_json(txt, cleaned, default_fresh)
        except Exception:
            continue

    return {"queries": [cleaned], "needs_fresh": default_fresh, "is_news": default_fresh}


async def search_tavily(
    client: httpx.AsyncClient,
    query: str,
    tavily_key: str,
    topic: str = "general",
    days: int | None = None,
    time_range: str | None = None,
    depth: str = "basic",
    max_results: int = 5,
) -> tuple[list[dict], str]:
    if not tavily_key or not query:
        return [], ""
    try:
        payload: dict = {
            "api_key": tavily_key,
            "query": query[:240],
            "max_results": max_results,
            "search_depth": depth,
            "include_answer": True,
        }
        if topic == "news":
            payload["topic"] = "news"
            if days:
                payload["days"] = days
        elif time_range:
            payload["time_range"] = time_range

        r = await client.post("https://api.tavily.com/search", json=payload, timeout=11.0)
        if r.status_code != 200:
            return [], ""
        data = r.json()
        summary = str(data.get("answer") or "").strip()
        items = []
        for it in (data.get("results") or [])[:max_results]:
            ti = str(it.get("title") or "").strip()
            co = str(it.get("content") or "").strip()
            u = str(it.get("url") or "").strip()
            pub = str(it.get("published_date") or "").strip()
            if co or ti:
                items.append({
                    "title": ti,
                    "snippet": co[:420],
                    "url": u,
                    "date": pub[:25],
                    "ts": parse_item_ts(pub),
                    "engine": "tavily",
                })
        return items, summary
    except Exception:
        return [], ""


async def search_serper(client: httpx.AsyncClient, query: str, serper_key: str, fresh: bool = False) -> list[dict]:
    if not serper_key or not query:
        return []
    try:
        payload: dict = {"q": query[:200], "gl": "in", "num": 5}
        if fresh:
            payload["tbs"] = "qdr:w"
        r = await client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            json=payload,
            timeout=9.0,
        )
        if r.status_code != 200:
            return []
        items = []
        for it in (r.json().get("organic") or [])[:5]:
            ti = str(it.get("title") or "").strip()
            sn = str(it.get("snippet") or "").strip()
            u = str(it.get("link") or "").strip()
            dt = str(it.get("date") or "").strip()
            if sn or ti:
                items.append({
                    "title": ti,
                    "snippet": sn[:380],
                    "url": u,
                    "date": dt[:20],
                    "ts": parse_item_ts(dt),
                    "engine": "serper",
                })
        return items
    except Exception:
        return []


async def search_google_news_rss(client: httpx.AsyncClient, query: str, fresh_days: int = 0) -> list[dict]:
    if not query:
        return []
    has_bn_script = bool(re.search(r"[\u0980-\u09FF]", query))
    hl = "bn" if has_bn_script else "en-IN"
    ceid = "IN:bn" if has_bn_script else "IN:en"
    q_str = query.strip()[:115]
    if fresh_days > 0 and "when:" not in q_str.lower():
        q_str = f"{q_str} when:{fresh_days}d"
    url = f"https://news.google.com/rss/search?q={quote_plus(q_str)}&hl={hl}&gl=IN&ceid={ceid}"
    try:
        r = await client.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8.0)
        if r.status_code != 200 or not r.text:
            return []
        root = ET.fromstring(r.text)
        items = []
        for item in root.findall(".//item")[:8]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            desc_raw = (item.findtext("description") or "").strip()
            desc = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", desc_raw)).strip()
            if title:
                ts_val = parse_item_ts(pub)
                items.append({
                    "title": title,
                    "snippet": desc[:340] if desc and desc.lower() != title.lower() else title,
                    "url": link,
                    "date": pub[:22],
                    "ts": ts_val,
                    "engine": "google-news-rss",
                })
        items.sort(key=lambda x: x.get("ts", 0.0), reverse=True)
        return items[:6]
    except Exception:
        return []


async def search_ddg_html(client: httpx.AsyncClient, query: str) -> list[dict]:
    if not query:
        return []
    try:
        r = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query[:200]},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=9.0,
        )
        if r.status_code != 200:
            return []
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, flags=re.S)
        titles = re.findall(r'class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r.text, flags=re.S)
        items = []
        for idx, sn in enumerate(snippets[:5]):
            clean_sn = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", sn)).strip()
            ti_href, ti_raw = titles[idx] if idx < len(titles) else ("", "")
            clean_ti = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ti_raw)).strip()
            if clean_sn:
                items.append({
                    "title": clean_ti or clean_sn[:70],
                    "snippet": clean_sn[:360],
                    "url": ti_href if ti_href.startswith("http") else "",
                    "date": "",
                    "ts": 0.0,
                    "engine": "ddg-web",
                })
        return items
    except Exception:
        return []


def merge_balanced_and_fresh(
    batches: list[list[dict]],
    needs_fresh: bool,
    dt_now: datetime,
    max_items: int = 10,
) -> tuple[str, list[dict], str]:
    """
    Round-robin interleave across ALL engines (so Tavily NEVER crowds out Google News RSS!),
    filter out stale 2019-2024 articles on fresh queries, and sort newest-first.
    """
    cur_yr = str(dt_now.year)
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    selected: list[dict] = []
    engines_used: list[str] = []

    def is_stale(it: dict) -> bool:
        if not needs_fresh:
            return False
        blob = f"{it.get('title','')} {it.get('date','')} {it.get('url','')}"
        if cur_yr in blob:
            return False
        if STALE_YEAR_RE.search(blob):
            return True
        ts = float(it.get("ts") or 0.0)
        if ts > 0 and (dt_now.timestamp() - ts) > 45 * 86400:
            return True
        return False

    # Round-robin pick 1 item at a time from each batch so every engine gets guaranteed slots
    non_empty = [b for b in batches if b]
    max_len = max((len(b) for b in non_empty), default=0)
    for idx in range(max_len):
        for batch in non_empty:
            if idx >= len(batch):
                continue
            it = batch[idx]
            if is_stale(it):
                continue
            u = (it.get("url") or "").strip()
            ti = (it.get("title") or "").strip()
            sn = (it.get("snippet") or "").strip()
            if not (ti or sn):
                continue
            tkey = re.sub(r"\W+", "", ti.lower())[:45]
            if (u and u in seen_urls) or (tkey and tkey in seen_titles):
                continue
            if u:
                seen_urls.add(u)
            if tkey:
                seen_titles.add(tkey)
            selected.append(it)
            eng = it.get("engine") or ""
            if eng and eng not in engines_used:
                engines_used.append(eng)
            if len(selected) >= max_items:
                break
        if len(selected) >= max_items:
            break

    # If strict freshness filtered everything out, allow non-filtered fallback
    if not selected:
        for batch in non_empty:
            for it in batch[:3]:
                if it.get("title") or it.get("snippet"):
                    selected.append(it)
                    eng = it.get("engine") or ""
                    if eng and eng not in engines_used:
                        engines_used.append(eng)
                if len(selected) >= max_items:
                    break

    # Sort newest timestamp first when freshness matters
    if needs_fresh:
        selected.sort(key=lambda x: (float(x.get("ts") or 0.0), 1 if cur_yr in (x.get("title", "") + x.get("snippet", "")) else 0), reverse=True)

    lines = []
    sources = []
    for it in selected[:max_items]:
        prefix = f"[{it['date']}] " if it.get("date") else ""
        src_tag = f"({it['engine']}) " if it.get("engine") else ""
        if it.get("snippet") and it["snippet"] != it.get("title"):
            lines.append(f"- {prefix}{src_tag}{it['title']}: {it['snippet']}")
        else:
            lines.append(f"- {prefix}{src_tag}{it['title']}")
        if it.get("title") and it.get("url") and len(sources) < 4:
            sources.append({"title": it["title"][:85], "url": it["url"]})

    if "google-news-rss" in engines_used and "tavily" in engines_used:
        primary_src = "tavily"
    elif "tavily" in engines_used:
        primary_src = "tavily"
    elif "google-news-rss" in engines_used:
        primary_src = "google-news-rss"
    elif "serper" in engines_used:
        primary_src = "serper"
    else:
        primary_src = engines_used[0] if engines_used else "none"

    return "\n".join(lines), sources, primary_src


async def verify_and_maybe_refine(
    client: httpx.AsyncClient,
    raw_prompt: str,
    context_text: str,
    used_queries: list[str],
    api_key: str,
    req_model: str,
    dt: datetime,
) -> str:
    today_str = dt.strftime("%B %d, %Y")
    yest_str = (dt - timedelta(days=1)).strftime("%B %d, %Y")
    d2_str = (dt - timedelta(days=2)).strftime("%B %d, %Y")

    check_prompt = (
        f"Current Date (IST): Today={today_str}, Yesterday={yest_str}, 2 days ago={d2_str}.\n"
        f"User question: \"{raw_prompt[:220]}\"\n"
        f"Queries tried: {used_queries}\n"
        f"Results:\n{context_text[:2400]}\n\n"
        f"Check carefully:\n"
        f"- If these results EXPLICITLY contain the verified winner/score/fact with a recent date close to {d2_str}–{today_str}, reply ONLY: OK\n"
        f"- If the results are missing the actual winner/scorecard or only show older matches/events, reply ONLY:\n"
        f"RETRY: <one sharper English query (5-12 words) to find the exact final result/scorecard>"
    )

    for mdl in build_fast_helper_models(req_model):
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            r = await client.post(
                url,
                json={
                    "contents": [{"role": "user", "parts": [{"text": check_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 48},
                },
                timeout=6.0,
            )
            if r.status_code == 200:
                txt = extract_answer_text(r.json()).strip()
                if txt.upper().startswith("RETRY:"):
                    refined = txt.split(":", 1)[1].strip(" \"'`")
                    if 4 <= len(refined) <= 130 and refined.lower() not in [q.lower() for q in used_queries]:
                        return refined
                return ""
        except Exception:
            continue
    return ""


async def agentic_live_search(
    client: httpx.AsyncClient,
    raw_prompt: str,
    api_key: str,
    req_model: str,
    dt: datetime,
) -> tuple[str, str, list[dict], list[str], int]:
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    serper_key = os.getenv("SERPER_API_KEY", "").strip()

    plan = await plan_search_queries(client, raw_prompt, api_key, req_model, dt)
    queries = plan.get("queries") or [raw_prompt]
    needs_fresh = bool(plan.get("needs_fresh"))
    is_news = bool(plan.get("is_news"))
    q1 = queries[0]
    q2 = queries[1] if len(queries) > 1 else ""

    # --- ROUND 1: Parallel Google News RSS (India, 7d fresh) + Tavily ---
    tasks = []
    # Put Google News RSS FIRST in tasks so it is ALWAYS prioritized in round-robin merge!
    if is_news or needs_fresh:
        tasks.append(search_google_news_rss(client, q1, fresh_days=7))
        if q2:
            tasks.append(search_google_news_rss(client, q2, fresh_days=7))

    if tavily_key:
        if needs_fresh and is_news:
            tasks.append(search_tavily(client, q1, tavily_key, topic="news", days=4, max_results=5))
            tasks.append(search_tavily(client, q2 or q1, tavily_key, topic="general", time_range="week", max_results=5))
        elif needs_fresh:
            tasks.append(search_tavily(client, q1, tavily_key, topic="general", time_range="week", max_results=5))
        else:
            tasks.append(search_tavily(client, q1, tavily_key, topic="general", max_results=6))

    if serper_key:
        tasks.append(search_serper(client, q1, serper_key, fresh=needs_fresh))

    if not tavily_key and not serper_key:
        tasks.append(search_ddg_html(client, q1))

    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    batches: list[list[dict]] = []
    for res in raw_results:
        if isinstance(res, Exception) or not res:
            continue
        if isinstance(res, tuple):
            its, _summ = res
            if its:
                batches.append(its)
        elif isinstance(res, list):
            batches.append(res)

    ctx_r1, srcs_r1, primary_src = merge_balanced_and_fresh(batches, needs_fresh, dt, max_items=10)
    rounds = 1
    tried_queries = [q for q in (q1, q2) if q]

    # --- ROUND 2: Agentic Self-Check + Targeted Deep Re-Search ---
    refined_q = ""
    if needs_fresh or not ctx_r1:
        if not ctx_r1:
            refined_q = q2 or q1
        else:
            refined_q = await verify_and_maybe_refine(client, raw_prompt, ctx_r1, tried_queries, api_key, req_model, dt)

    if refined_q:
        rounds = 2
        tried_queries.append(refined_q)
        r2_tasks = [search_google_news_rss(client, refined_q, fresh_days=10)]
        if tavily_key:
            r2_tasks.append(
                search_tavily(client, refined_q, tavily_key, topic="general", time_range="week", depth="advanced", max_results=5)
            )
        else:
            r2_tasks.append(search_ddg_html(client, refined_q))

        r2_raw = await asyncio.gather(*r2_tasks, return_exceptions=True)
        r2_batches: list[list[dict]] = []
        for res in r2_raw:
            if isinstance(res, Exception) or not res:
                continue
            if isinstance(res, tuple):
                its, _summ = res
                if its:
                    r2_batches.append(its)
            elif isinstance(res, list):
                r2_batches.append(res)

        final_ctx, final_srcs, primary_src = merge_balanced_and_fresh(r2_batches + batches, needs_fresh, dt, max_items=12)
        return final_ctx, primary_src, final_srcs, tried_queries, rounds

    return ctx_r1, primary_src, srcs_r1, tried_queries, rounds


@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v23",
        "uptime_sec": int(time.time() - APP_START_TS),
    }


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v23",
        "anti_hallucination": True,
        "balanced_rss_tavily": True,
        "agentic_thinking": True,
        "double_search": True,
        "vision_enabled": True,
        "tavily_configured": bool(os.getenv("TAVILY_API_KEY", "").strip()),
        "serper_configured": bool(os.getenv("SERPER_API_KEY", "").strip()),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "cache_entries": len(AI_CACHE),
        "uptime_sec": int(time.time() - APP_START_TS),
    }


@app.post("/api/ai/ask")
async def ask_ai(req: AskReq):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured on Render server")

    has_media = bool(req.image_data_url or req.file_data_url or req.file_text)
    lang = detect_lang(req.prompt)
    if req.mode == "bangla" and lang == "en":
        lang = "bn"

    wants_bilingual = bool(
        re.search(r"\b(bilingual|bangla\s*\+?\s*english|english\s*\+?\s*bangla|translate)\b", req.prompt or "", re.I)
    )
    if wants_bilingual:
        lang_rule = "Respond clearly in the exact bilingual or translated format requested by the user."
    else:
        lang_rule = {
            "bn": "STRICT LANGUAGE: Reply 100% in natural, clear Bengali script (বাংলা). Keep technical terms natural.",
            "bn_latn": "STRICT LANGUAGE: The user wrote in Romanized Bengali (Banglish). Reply 100% in natural Romanized Bengali using Latin letters (e.g., 'India 30 run-e jiteche...'). Do NOT switch to Bengali script or full English.",
            "hi": "STRICT LANGUAGE: Reply 100% in natural Devanagari Hindi.",
            "hi_latn": "STRICT LANGUAGE: The user wrote in Romanized Hindi (Hinglish). Reply 100% in natural Romanized Hindi using Latin letters.",
            "en": "STRICT LANGUAGE: Reply 100% in clear, natural Indian English without mixing Bengali or Hindi.",
        }[lang]

    use_web = (not has_media) and needs_live_web(req.prompt, req.force_web, req.mode)

    cache_key = ""
    if not has_media and len(req.history or []) <= 2:
        raw_k = f"v23|{req.mode}|{lang}|{use_web}|{(req.prompt or '').strip().lower()}"
        cache_key = hashlib.sha256(raw_k.encode("utf-8")).hexdigest()[:24]
        cached_val = cache_get(cache_key)
        if cached_val:
            return {**cached_val, "cached": True}

    dt_now = now_ist()
    today_str = dt_now.strftime("%A, %B %d, %Y")
    yest_str = (dt_now - timedelta(days=1)).strftime("%A, %B %d, %Y")
    d2_str = (dt_now - timedelta(days=2)).strftime("%A, %B %d, %Y")

    web_ctx, web_src, sources, search_queries, search_rounds = ("", "none", [], [], 0)

    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
        if use_web:
            web_ctx, web_src, sources, search_queries, search_rounds = await agentic_live_search(
                client, req.prompt, api_key, req.model, dt_now
            )

        mode_boost = {
            "exam": "EXAM MODE: Give crisp exam-ready answer first, step-by-step math/logic verification, elimination trick, and common negative-marking trap.",
            "web": "LIVE RESEARCH MODE: Verify dates and exact wording in the live snippets below. Report the MOST RECENT confirmed event accurately.",
            "code": "CODE MODE: Provide clean, copy-paste-ready runnable code with concise explanation and edge-case tips.",
            "bangla": "BANGLA TUTOR MODE: Explain warmly in natural Bengali with easy real-life examples.",
            "tutor": "UNIVERSAL PRO MODE: Think carefully before answering. Give the direct answer upfront, clearly structured with headings/bullets, step-by-step math when needed.",
        }.get(req.mode, "")

        web_block = (
            f"\n\nLIVE NEWS & WEB SNIPPETS (newest-first, fetched {today_str} IST, queries={search_queries}):\n"
            f"{web_ctx}\n"
            "STRICT ANTI-HALLUCINATION & FACT-LOCK RULES:\n"
            f"1. Today is {today_str} | Yesterday was {yest_str} | 2 days ago was {d2_str}.\n"
            "2. ONLY state a winner, score, margin, stadium, or series score if it is EXPLICITLY written in the snippets above for THAT EXACT match/date.\n"
            "3. NEVER combine details from two different matches (for example, do NOT take a venue from Match 1 and a winning margin from another match).\n"
            "4. If the user asked about 'yesterday' and the latest completed match was 2 days ago, clearly state the exact date of that latest match.\n"
            "5. If a detail (like stadium or exact score) is NOT in the snippets, omit it instead of guessing!"
            if web_ctx
            else ""
        )

        acc_rule = (
            f"CURRENT DATE (IST): Today is {today_str} (Yesterday: {yest_str}). Never claim it is 2024 or any past year. "
            "Reason step-by-step internally before writing. Never fabricate facts, scores, venues, or dates."
        )

        sys_prompt = f"{req.system} {mode_boost} {acc_rule} {lang_rule}{web_block}".strip()

        contents = []
        for m in (req.history or [])[-10:]:
            if isinstance(m, dict) and m.get("text"):
                role = "user" if m.get("role") == "user" else "model"
                contents.append({"role": role, "parts": [{"text": str(m["text"])[:2400]}]})

        prompt_text = (req.prompt or "").strip()
        if req.file_text:
            fname = req.file_name or "attached_file"
            prompt_text = f"{prompt_text}\n\n[Attached File: {fname}]\n{req.file_text[:15000]}"

        user_parts = [{"text": prompt_text or "Analyze the attached image or document carefully and solve step-by-step."}]
        img_part = parse_data_url(req.image_data_url)
        if img_part:
            user_parts.append({"inlineData": img_part})
        file_part = parse_data_url(req.file_data_url)
        if file_part:
            user_parts.append({"inlineData": file_part})

        if contents and contents[-1]["role"] == "user" and contents[-1]["parts"][0].get("text") == req.prompt:
            contents[-1]["parts"] = user_parts
        else:
            contents.append({"role": "user", "parts": user_parts})

        models_to_try = build_answer_model_chain(req.model)
        last_err = None
        last_status = 502

        for mdl in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            gen_cfg: dict = {"temperature": 0.1, "topP": 0.8, "maxOutputTokens": 4096}
            if ("2.5" in mdl or "3.5" in mdl) and "lite" not in mdl:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 1024}

            payload: dict = {
                "contents": contents,
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "generationConfig": gen_cfg,
            }
            if not has_media:
                payload["tools"] = [{"google_search": {}}]

            try:
                r = await client.post(url, json=payload, timeout=36.0)
                data = r.json() if r.content else {}

                if r.status_code >= 400 and "tools" in payload:
                    payload.pop("tools", None)
                    r = await client.post(url, json=payload, timeout=36.0)
                    data = r.json() if r.content else {}

                if r.status_code >= 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                    payload["generationConfig"].pop("thinkingConfig", None)
                    r = await client.post(url, json=payload, timeout=36.0)
                    data = r.json() if r.content else {}

                if r.status_code == 200:
                    text = extract_answer_text(data)
                    if text:
                        g_srcs = extract_grounding_sources(data)
                        if not sources:
                            sources = g_srcs
                        final_src = (
                            web_src
                            if web_ctx
                            else ("gemini-vision" if has_media else ("google-grounding" if sources else "gemini"))
                        )
                        resp_obj = {
                            "text": clean_output(text),
                            "lang": lang,
                            "search_queries": search_queries,
                            "search_rounds": search_rounds,
                            "web_used": bool(web_ctx or sources),
                            "vision_used": has_media,
                            "thinking_used": "thinkingConfig" in payload.get("generationConfig", {}),
                            "source": final_src,
                            "sources": sources[:4],
                            "model_used": mdl,
                            "cached": False,
                        }
                        if cache_key:
                            cache_set(cache_key, resp_obj, 300 if use_web else 5400)
                        return resp_obj

                last_status = r.status_code
                last_err = data
            except Exception as exc:
                last_status = 502
                last_err = str(exc)

    raise HTTPException(status_code=last_status, detail=last_err or "All Gemini models failed")
