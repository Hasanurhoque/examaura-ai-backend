from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
import asyncio, hashlib, json, os, re, time
import httpx

APP_START_TS = time.time()
IST = timezone(timedelta(hours=5, minutes=30))

app = FastAPI(title="ExamAura Super AI Proxy (v22 - Agentic Thinking + Double-Search + Vision)")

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
    model: str = "gemini-2.5-flash"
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
    """Extract only visible answer parts from Gemini response, skipping internal thought parts."""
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
    # Fallback line split
    lines = [ln.strip(" \"'`-*•1234567890.") for ln in txt.splitlines() if 3 <= len(ln.strip()) <= 140]
    qs = lines[:2] if lines else [fallback_query]
    return {"queries": qs, "needs_fresh": default_fresh, "is_news": default_fresh}


async def plan_search_queries(client: httpx.AsyncClient, raw_prompt: str, api_key: str, dt: datetime) -> dict:
    """Step 1 (Agentic Planner): Fix typos/Banglish and create 2 complementary sharp English search queries."""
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
        f"You are a web search query planner. The user asked (possibly in Banglish, Bangla, Hindi, Hinglish, or with typos):\n"
        f"\"{cleaned[:280]}\"\n\n"
        f"Generate a JSON object ONLY (no markdown, no extra text):\n"
        f'{{"queries": ["query 1", "query 2"], "needs_fresh": true/false, "is_news": true/false}}\n'
        f"Rules:\n"
        f"- Fix all spelling mistakes (e.g. 'cricet mache' -> 'cricket match', 'westbemgol' -> 'West Bengal').\n"
        f"- Query 1: Exact, concise English search query with the current month/year ({month_yr}) or recent dates ({d2_str} / {yest_str} / {today_str}) if asking about recent/yesterday/today events.\n"
        f"- Query 2: A complementary angle (e.g. for sports: 'latest match scorecard result T20I ODI {month_yr}'; for news/exams: 'latest official update {month_yr}').\n"
        f"- Keep each query 5 to 12 words."
    )

    for mdl in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            r = await client.post(
                url,
                json={
                    "contents": [{"role": "user", "parts": [{"text": planner_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 140},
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
    max_results: int = 5,
) -> tuple[list[dict], str]:
    if not tavily_key or not query:
        return [], ""
    try:
        payload: dict = {
            "api_key": tavily_key,
            "query": query[:240],
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": True,
        }
        if topic == "news":
            payload["topic"] = "news"
            if days:
                payload["days"] = days
        elif time_range:
            payload["time_range"] = time_range

        r = await client.post("https://api.tavily.com/search", json=payload, timeout=10.0)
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
                items.append({"title": ti, "snippet": co[:380], "url": u, "date": pub[:16], "engine": "tavily"})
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
                items.append({"title": ti, "snippet": sn[:360], "url": u, "date": dt[:18], "engine": "serper"})
        return items
    except Exception:
        return []


async def search_google_news_rss(client: httpx.AsyncClient, query: str) -> list[dict]:
    if not query:
        return []
    has_bn_script = bool(re.search(r"[\u0980-\u09FF]", query))
    hl = "bn" if has_bn_script else "en-IN"
    ceid = "IN:bn" if has_bn_script else "IN:en"
    q = quote_plus(query.strip()[:120])
    url = f"https://news.google.com/rss/search?q={q}&hl={hl}&gl=IN&ceid={ceid}"
    try:
        r = await client.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8.0)
        if r.status_code != 200 or not r.text:
            return []
        root = ET.fromstring(r.text)
        items = []
        for item in root.findall(".//item")[:6]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                items.append({"title": title, "snippet": title, "url": link, "date": pub[:16], "engine": "google-news-rss"})
        return items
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
                    "engine": "ddg-web",
                })
        return items
    except Exception:
        return []


def merge_and_dedupe(batches: list[list[dict]], max_items: int = 10) -> tuple[str, list[dict], str]:
    merged: list[dict] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    engines_used: list[str] = []

    for batch in batches:
        for it in (batch or []):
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
            merged.append(it)
            eng = it.get("engine") or ""
            if eng and eng not in engines_used:
                engines_used.append(eng)
            if len(merged) >= max_items:
                break
        if len(merged) >= max_items:
            break

    lines = []
    sources = []
    for it in merged:
        prefix = f"[{it['date']}] " if it.get("date") else ""
        src_tag = f"({it['engine']}) " if it.get("engine") else ""
        if it.get("snippet") and it["snippet"] != it.get("title"):
            lines.append(f"- {prefix}{src_tag}{it['title']}: {it['snippet']}")
        else:
            lines.append(f"- {prefix}{src_tag}{it['title']}")
        if it.get("title") and it.get("url") and len(sources) < 4:
            sources.append({"title": it["title"][:85], "url": it["url"]})

    primary_src = "tavily" if "tavily" in engines_used else (
        "serper" if "serper" in engines_used else (
            "google-news-rss" if "google-news-rss" in engines_used else (
                engines_used[0] if engines_used else "none"
            )
        )
    )
    return "\n".join(lines), sources, primary_src


async def verify_and_maybe_refine(
    client: httpx.AsyncClient,
    raw_prompt: str,
    context_text: str,
    used_queries: list[str],
    api_key: str,
    dt: datetime,
) -> str:
    """Step 3 (Agentic Self-Check): Check if Round 1 results actually cover the latest date/answer; if not, suggest a sharper Round 2 query."""
    today_str = dt.strftime("%B %d, %Y")
    yest_str = (dt - timedelta(days=1)).strftime("%B %d, %Y")
    d2_str = (dt - timedelta(days=2)).strftime("%B %d, %Y")

    check_prompt = (
        f"Current Date (IST): Today={today_str}, Yesterday={yest_str}, 2 days ago={d2_str}.\n"
        f"User question: \"{raw_prompt[:220]}\"\n"
        f"Queries already tried: {used_queries}\n"
        f"Search results obtained:\n{context_text[:2200]}\n\n"
        f"Decide quickly:\n"
        f"- If these results ALREADY contain fresh, relevant facts/scores/dates that accurately answer the user's question, reply with ONLY: OK\n"
        f"- If the results are TOO OLD (e.g. from weeks/months ago when user asked about yesterday/today/latest), or missing the actual winner/score/fact, reply with ONLY:\n"
        f"RETRY: <one different, more specific English search query (5-12 words) targeting the exact latest event/score/date>\n"
    )

    for mdl in ("gemini-2.5-flash-lite", "gemini-2.5-flash"):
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
    dt: datetime,
) -> tuple[str, str, list[dict], list[str], int]:
    """Full Agentic Search Pipeline: Plan -> Parallel Multi-Source R1 -> Self-Check -> Optional Targeted R2."""
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    serper_key = os.getenv("SERPER_API_KEY", "").strip()

    plan = await plan_search_queries(client, raw_prompt, api_key, dt)
    queries = plan.get("queries") or [raw_prompt]
    needs_fresh = bool(plan.get("needs_fresh"))
    is_news = bool(plan.get("is_news"))
    q1 = queries[0]
    q2 = queries[1] if len(queries) > 1 else ""

    # --- ROUND 1: Parallel Multi-Source Fetch ---
    tasks = []
    if tavily_key:
        if needs_fresh and is_news:
            # Strict 3-day news search + 7-day general search (catches live scorecards + breaking news together!)
            tasks.append(search_tavily(client, q1, tavily_key, topic="news", days=3, max_results=5))
            tasks.append(search_tavily(client, q2 or q1, tavily_key, topic="general", time_range="week", max_results=5))
        elif needs_fresh:
            tasks.append(search_tavily(client, q1, tavily_key, topic="general", time_range="week", max_results=6))
            if q2:
                tasks.append(search_tavily(client, q2, tavily_key, topic="general", time_range="month", max_results=4))
        else:
            tasks.append(search_tavily(client, q1, tavily_key, topic="general", max_results=6))

    if serper_key:
        tasks.append(search_serper(client, q1, serper_key, fresh=needs_fresh))

    # Always run Google News RSS in parallel for news/fresh queries (free, ultra-fast India breaking headlines)
    if is_news or needs_fresh:
        tasks.append(search_google_news_rss(client, q1))

    if not tavily_key and not serper_key:
        tasks.append(search_ddg_html(client, q1))
        if q2:
            tasks.append(search_google_news_rss(client, q2))

    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    batches: list[list[dict]] = []
    summaries: list[str] = []
    for res in raw_results:
        if isinstance(res, Exception) or not res:
            continue
        if isinstance(res, tuple):
            its, summ = res
            if its:
                batches.append(its)
            if summ:
                summaries.append(summ)
        elif isinstance(res, list):
            batches.append(res)

    ctx_r1, srcs_r1, primary_src = merge_and_dedupe(batches, max_items=8)
    if summaries:
        ctx_r1 = f"Direct Summary: {summaries[0]}\n{ctx_r1}".strip()

    rounds = 1
    tried_queries = [q for q in (q1, q2) if q]

    # --- ROUND 2: Agentic Self-Verification & Auto Re-Search ---
    refined_q = ""
    if needs_fresh or not ctx_r1:
        if not ctx_r1:
            refined_q = q2 or q1
        else:
            refined_q = await verify_and_maybe_refine(client, raw_prompt, ctx_r1, tried_queries, api_key, dt)

    if refined_q:
        rounds = 2
        tried_queries.append(refined_q)
        r2_tasks = []
        if tavily_key:
            # Round 2 uses broader general search (no tight 3-day news cutoff) so recent match reports/scorecards are never missed
            r2_tasks.append(search_tavily(client, refined_q, tavily_key, topic="general", time_range="month", max_results=6))
        r2_tasks.append(search_google_news_rss(client, refined_q))
        if not tavily_key:
            r2_tasks.append(search_ddg_html(client, refined_q))

        r2_raw = await asyncio.gather(*r2_tasks, return_exceptions=True)
        r2_batches: list[list[dict]] = []
        for res in r2_raw:
            if isinstance(res, Exception) or not res:
                continue
            if isinstance(res, tuple):
                its, summ = res
                if its:
                    r2_batches.append(its)
                if summ:
                    summaries.append(summ)
            elif isinstance(res, list):
                r2_batches.append(res)

        # Put Round 2 fresh targeted batches FIRST so they take priority, followed by Round 1
        final_ctx, final_srcs, primary_src = merge_and_dedupe(r2_batches + batches, max_items=10)
        if summaries:
            final_ctx = f"Direct Summary: {summaries[-1]}\n{final_ctx}".strip()
        return final_ctx, primary_src, final_srcs, tried_queries, rounds

    return ctx_r1, primary_src, srcs_r1, tried_queries, rounds


def build_model_chain(requested: str, prefer_thinking: bool = True) -> list[str]:
    req = (requested or "").strip()
    if prefer_thinking:
        # Prioritize full gemini-2.5-flash (supports deep thinkingConfig) first, then user's model & fast fallbacks
        candidates = ["gemini-2.5-flash", req, "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    else:
        candidates = [req, "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    out = []
    for m in candidates:
        if m and m not in out:
            out.append(m)
    return out


@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v22",
        "uptime_sec": int(time.time() - APP_START_TS),
    }


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v22",
        "agentic_thinking": True,
        "double_search": True,
        "query_rewriter": True,
        "vision_enabled": True,
        "google_news_rss": True,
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

    # Smart cache (5 min TTL for live web so breaking news stays fresh; 90 min for static study)
    cache_key = ""
    if not has_media and len(req.history or []) <= 2:
        raw_k = f"v22|{req.mode}|{lang}|{use_web}|{(req.prompt or '').strip().lower()}"
        cache_key = hashlib.sha256(raw_k.encode("utf-8")).hexdigest()[:24]
        cached_val = cache_get(cache_key)
        if cached_val:
            return {**cached_val, "cached": True}

    dt_now = now_ist()
    today_str = dt_now.strftime("%A, %B %d, %Y")
    yest_str = (dt_now - timedelta(days=1)).strftime("%A, %B %d, %Y")
    d2_str = (dt_now - timedelta(days=2)).strftime("%A, %B %d, %Y")

    web_ctx, web_src, sources, search_queries, search_rounds = ("", "none", [], [], 0)

    async with httpx.AsyncClient(timeout=42.0, follow_redirects=True) as client:
        if use_web:
            web_ctx, web_src, sources, search_queries, search_rounds = await agentic_live_search(
                client, req.prompt, api_key, dt_now
            )

        mode_boost = {
            "exam": "EXAM MODE: Give crisp exam-ready answer first, step-by-step math/logic verification, elimination trick, and common negative-marking trap.",
            "web": "LIVE RESEARCH MODE: Carefully compare dates across all search snippets, pick the MOST RECENT verified event/match/news, and answer directly with exact date, score, and key facts.",
            "code": "CODE MODE: Provide clean, copy-paste-ready runnable code with concise explanation and edge-case tips.",
            "bangla": "BANGLA TUTOR MODE: Explain warmly in natural Bengali with easy real-life examples.",
            "tutor": "UNIVERSAL PRO MODE: Think carefully before answering. Give the direct answer upfront, clearly structured with headings/bullets, step-by-step math when needed, and practical clarity.",
        }.get(req.mode, "")

        web_block = (
            f"\n\nVERIFIED LIVE WEB & NEWS RESULTS (source={web_src}, rounds={search_rounds}, queries={search_queries}, fetched on {today_str} IST):\n"
            f"{web_ctx}\n"
            "CRITICAL DATE VERIFICATION RULES:\n"
            f"1. Today is {today_str}, Yesterday was {yest_str}, 2 days ago was {d2_str}.\n"
            "2. Check the EXACT DATE of every snippet above. ALWAYS prefer the most recent event closest to Today/Yesterday.\n"
            "3. If the user asked about 'yesterday'/'ager diner' and no event happened on that exact date, clearly say so AND immediately report the most recent completed event (e.g. from 2 days ago) with its exact date and result — do NOT confuse a 10-day-old match as yesterday's match!\n"
            "4. Never mix facts from two different matches/events together."
            if web_ctx
            else ""
        )

        acc_rule = (
            f"CURRENT DATE & TIME (IST): Today is {today_str} (Yesterday: {yest_str}). Never claim it is 2024 or any past year. "
            "Reason carefully internally before writing: verify dates, cross-check numbers/scores, and compute math step-by-step. "
            "Give the direct answer in sentence 1 without robotic filler. Never invent facts, scores, or dates."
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

        models_to_try = build_model_chain(req.model, prefer_thinking=True)
        last_err = None
        last_status = 502

        for mdl in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            gen_cfg: dict = {"temperature": 0.15, "topP": 0.85, "maxOutputTokens": 4096}
            # Enable native internal reasoning (Thinking Mode) on Gemini 2.5 models
            if "2.5" in mdl:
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

                # Graceful retry 1: drop tools if unsupported on this model/key
                if r.status_code >= 400 and "tools" in payload:
                    payload.pop("tools", None)
                    r = await client.post(url, json=payload, timeout=36.0)
                    data = r.json() if r.content else {}

                # Graceful retry 2: drop thinkingConfig if model rejects it
                if r.status_code >= 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                    payload["generationConfig"].pop("thinkingConfig", None)
                    r = await client.post(url, json=payload, timeout=36.0)
                    data = r.json() if r.content else {}

                if r.status_code == 200:
                    text = extract_answer_text(data)
                    if text:
                        if not sources:
                            sources = extract_grounding_sources(data)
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
