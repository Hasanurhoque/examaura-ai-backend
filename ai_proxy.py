from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
import os, re, time, hashlib, httpx

APP_START_TS = time.time()
IST = timezone(timedelta(hours=5, minutes=30))
app = FastAPI(title="ExamAura Super AI Proxy (v21 - Smart Query Rewrite + Live Web + Vision)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Smart in-memory TTL cache (instant repeat answers + saves Gemini & Tavily quota)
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
    r"sarkari|porikkha|uttorta|uttor|proshno|shudhu|sudhu|baki|ekdom|akdom)\b",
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
    r"sarkari|modi|mamata|jiteche|jitlo|hereche|harlo|jeeta)\b",
    re.I,
)

RECENT_TIME_RE = re.compile(
    r"\b(today|yesterday|now|latest|recent|breaking|live|ajker|ajke|ager\s+diner|gotokal|kalke|"
    r"ekhon|akhon|bortoman|taza|khobor|this week|last match|last night|aaj|kal|pichle)\b",
    re.I,
)

NEWS_RE = re.compile(
    r"\b(news|headline|breaking|current affairs|today|ajker|khobor|taza|election|update|match|mache|cricket|cricet|score|ipl|budget|notification|result)\b",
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

async def rewrite_search_query(raw_prompt: str, lang: str, api_key: str, dt: datetime) -> str:
    """Convert Banglish/Bangla/Hindi/typos + relative dates into a clean English search query."""
    cleaned = re.sub(r"\s+", " ", (raw_prompt or "").strip())
    if not cleaned:
        return ""
    needs_rewrite = (
        (lang != "en")
        or bool(RECENT_TIME_RE.search(cleaned))
        or bool(re.search(r"\b(cricet|mache|westbemgo|bortoman|ajker|ager|gotokal)\b", cleaned, re.I))
    )
    if not needs_rewrite and len(cleaned.split()) <= 10:
        return cleaned

    today_str = dt.strftime("%B %d, %Y")
    yest_str = (dt - timedelta(days=1)).strftime("%B %d, %Y")
    month_yr = dt.strftime("%B %Y")

    rewrite_prompt = (
        f"Today is {today_str} (Yesterday was {yest_str}, current month is {month_yr}). "
        f"Convert the user's question (which may be in Bangla, Banglish, Hindi, Hinglish, or contain spelling typos) "
        f"into ONE clean, accurate English web search query (5 to 12 words). "
        f"Fix all spelling typos, expand relative words like 'ager diner'/'gotokal'/'yesterday' or 'ajker'/'today' "
        f"using {month_yr} or {yest_str}/{today_str}. Return ONLY the search query text, no quotes or explanation.\n"
        f"User question: {cleaned[:260]}"
    )

    async with httpx.AsyncClient(timeout=7.0) as client:
        for mdl in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
                r = await client.post(
                    url,
                    json={
                        "contents": [{"role": "user", "parts": [{"text": rewrite_prompt}]}],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 45},
                    },
                )
                if r.status_code == 200:
                    data = r.json()
                    q = "".join(
                        p.get("text", "")
                        for c in data.get("candidates", [])
                        for p in c.get("content", {}).get("parts", [])
                    ).strip()
                    q = q.splitlines()[0].strip(" \"'`-*•")
                    if 3 <= len(q) <= 140:
                        return q
            except Exception:
                continue
    return cleaned

async def fetch_google_news_rss(client: httpx.AsyncClient, query: str) -> tuple[str, list[dict]]:
    has_bn_script = bool(re.search(r"[\u0980-\u09FF]", query or ""))
    hl = "bn" if has_bn_script else "en-IN"
    ceid = "IN:bn" if has_bn_script else "IN:en"
    q = quote_plus((query or "India latest news").strip()[:120])
    url = f"https://news.google.com/rss/search?q={q}&hl={hl}&gl=IN&ceid={ceid}"
    try:
        r = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or not r.text:
            return "", []
        root = ET.fromstring(r.text)
        lines, sources = [], []
        for item in root.findall(".//item")[:6]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                lines.append(f"- {title}" + (f" ({pub[:16]})" if pub else ""))
                if link:
                    sources.append({"title": title[:85], "url": link})
        if lines:
            return "\n".join(lines), sources[:4]
    except Exception:
        pass
    return "", []

async def fetch_live_web_context(query: str, raw_prompt: str) -> tuple[str, str, list[dict]]:
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    combined = f"{query} {raw_prompt}"
    is_news = bool(NEWS_RE.search(combined))
    is_recent = bool(RECENT_TIME_RE.search(combined))
    sources: list[dict] = []

    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        # Layer 1: Tavily Search API with freshness filter
        if tavily_key:
            for time_range in (["month", None] if is_recent else [None]):
                try:
                    payload = {
                        "api_key": tavily_key,
                        "query": query[:240],
                        "max_results": 6,
                        "search_depth": "basic",
                        "include_answer": True,
                    }
                    if is_news and time_range:
                        payload["topic"] = "news"
                        payload["days"] = 14
                    elif time_range:
                        payload["time_range"] = time_range

                    r = await client.post("https://api.tavily.com/search", json=payload)
                    if r.status_code == 200:
                        data = r.json()
                        lines = []
                        if data.get("answer"):
                            lines.append(f"Direct Summary: {data['answer']}")
                        for it in (data.get("results") or [])[:6]:
                            ti = (it.get("title") or "").strip()
                            co = (it.get("content") or "").strip()
                            u = (it.get("url") or "").strip()
                            pub = (it.get("published_date") or "").strip()
                            if co:
                                prefix = f"[{pub[:16]}] " if pub else ""
                                lines.append(f"- {prefix}{ti}: {co[:360]}")
                            if ti and u:
                                sources.append({"title": ti[:85], "url": u})
                        if lines:
                            return "\n".join(lines[:7]), "tavily", sources[:4]
                except Exception:
                    pass

        # Layer 2: Serper.dev Google Search
        if serper_key:
            try:
                r = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": query[:200], "gl": "in", "num": 6},
                )
                if r.status_code == 200:
                    org = r.json().get("organic", [])
                    lines = []
                    for it in org[:5]:
                        ti = (it.get("title") or "").strip()
                        sn = (it.get("snippet") or "").strip()
                        u = (it.get("link") or "").strip()
                        if sn:
                            lines.append(f"- {ti}: {sn}")
                        if ti and u:
                            sources.append({"title": ti[:85], "url": u})
                    if lines:
                        return "\n".join(lines[:5]), "serper", sources[:4]
            except Exception:
                pass

        # Layer 3: Google News RSS (India — zero-key)
        if is_news:
            rss_ctx, rss_srcs = await fetch_google_news_rss(client, query)
            if rss_ctx:
                return rss_ctx, "google-news-rss", rss_srcs

        # Layer 4: DuckDuckGo HTML Search
        try:
            r = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query[:200]},
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            )
            if r.status_code == 200:
                snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, flags=re.S)
                titles = re.findall(r'class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r.text, flags=re.S)
                parts = []
                for idx, sn in enumerate(snippets[:5]):
                    clean_sn = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", sn)).strip()
                    ti_href, ti_raw = titles[idx] if idx < len(titles) else ("", "")
                    clean_ti = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ti_raw)).strip()
                    if clean_sn:
                        parts.append(f"- {clean_ti}: {clean_sn}" if clean_ti else f"- {clean_sn}")
                    if clean_ti and ti_href.startswith("http"):
                        sources.append({"title": clean_ti[:85], "url": ti_href})
                if parts:
                    return "\n".join(parts[:5]), "ddg-web", sources[:4]
        except Exception:
            pass

        # Layer 5: Google News RSS fallback
        rss_ctx, rss_srcs = await fetch_google_news_rss(client, query)
        if rss_ctx:
            return rss_ctx, "google-news-rss", rss_srcs

        # Layer 6: DuckDuckGo Instant Answer
        try:
            r = await client.get("https://api.duckduckgo.com/", params={"q": query[:180], "format": "json", "no_html": 1})
            if r.status_code == 200:
                d = r.json()
                parts = []
                if d.get("AbstractText"):
                    parts.append(f"- {d.get('Heading','')}: {d.get('AbstractText')}")
                for rt in (d.get("RelatedTopics") or [])[:4]:
                    if isinstance(rt, dict) and rt.get("Text"):
                        parts.append(f"- {rt.get('Text')}")
                if parts:
                    return "\n".join(parts[:5]), "duckduckgo", sources[:4]
        except Exception:
            pass

    return "", "none", []

def build_model_chain(requested: str) -> list[str]:
    candidates = [
        (requested or "").strip(),
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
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
        "version": "v21",
        "uptime_sec": int(time.time() - APP_START_TS),
    }

@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v21",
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

    wants_bilingual = bool(re.search(r"\b(bilingual|bangla\s*\+?\s*english|english\s*\+?\s*bangla|translate)\b", req.prompt or "", re.I))
    if wants_bilingual:
        lang_rule = "Respond clearly in the exact bilingual or translated format requested by the user."
    else:
        lang_rule = {
            "bn": "STRICT LANGUAGE: Reply 100% in natural, clear Bengali script (বাংলা). Keep technical terms natural.",
            "bn_latn": "STRICT LANGUAGE: The user wrote in Romanized Bengali (Banglish). Reply 100% in natural Romanized Bengali using Latin letters (e.g., 'India jiteche...'). Do NOT switch to Bengali script or full English.",
            "hi": "STRICT LANGUAGE: Reply 100% in natural Devanagari Hindi.",
            "hi_latn": "STRICT LANGUAGE: The user wrote in Romanized Hindi (Hinglish). Reply 100% in natural Romanized Hindi using Latin letters.",
            "en": "STRICT LANGUAGE: Reply 100% in clear, natural Indian English without mixing Bengali or Hindi.",
        }[lang]

    use_web = (not has_media) and needs_live_web(req.prompt, req.force_web, req.mode)

    cache_key = ""
    if not has_media and len(req.history or []) <= 2:
        raw_k = f"v21|{req.mode}|{lang}|{use_web}|{(req.prompt or '').strip().lower()}"
        cache_key = hashlib.sha256(raw_k.encode("utf-8")).hexdigest()[:24]
        cached_val = cache_get(cache_key)
        if cached_val:
            return {**cached_val, "cached": True}

    dt_now = now_ist()
    today_str = dt_now.strftime("%A, %B %d, %Y")
    yest_str = (dt_now - timedelta(days=1)).strftime("%A, %B %d, %Y")

    search_q = ""
    web_ctx, web_src, sources = ("", "none", [])
    if use_web:
        search_q = await rewrite_search_query(req.prompt, lang, api_key, dt_now)
        web_ctx, web_src, sources = await fetch_live_web_context(search_q, req.prompt)

    mode_boost = {
        "exam": "EXAM MODE: Give crisp exam-ready answer first, step-by-step math/logic verification, elimination trick, and common negative-marking trap.",
        "web": "LIVE WEB MODE: Answer directly with the latest verified result/facts, exact dates, and scores if relevant.",
        "code": "CODE MODE: Provide clean, copy-paste-ready runnable code with concise explanation and edge-case tips.",
        "bangla": "BANGLA TUTOR MODE: Explain warmly in natural Bengali with easy real-life examples.",
        "tutor": "UNIVERSAL PRO MODE: Give the direct answer first, structured with clear headings/bullets, step-by-step math when needed, and practical clarity.",
    }.get(req.mode, "")

    web_block = (
        f"\n\nLIVE WEB SEARCH RESULTS ({web_src}, query='{search_q}', fetched on {today_str} IST):\n{web_ctx}\n"
        "Use the MOST RECENT verified results matching the user's timeframe. Ignore unrelated or months-old results unless no newer event exists."
        if web_ctx else ""
    )
    acc_rule = (
        f"CURRENT DATE (IST): Today is {today_str}. Yesterday was {yest_str}. Never claim the current year is 2024 or any past year. "
        "Answer the user's exact question directly in the first sentence. Verify math step-by-step. "
        "Never invent facts, scores, or dates; if no match/event happened yesterday, state the latest completed match/event clearly with its date."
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

    user_parts = [{"text": prompt_text or "Analyze the attached image or document carefully and explain step-by-step."}]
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

    models_to_try = build_model_chain(req.model)
    last_err = None
    last_status = 502

    async with httpx.AsyncClient(timeout=38.0) as client:
        for mdl in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            payload = {
                "contents": contents,
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "generationConfig": {"temperature": 0.15, "topP": 0.85, "maxOutputTokens": 4096},
            }
            if not has_media:
                payload["tools"] = [{"google_search": {}}]

            try:
                r = await client.post(url, json=payload)
                data = r.json() if r.content else {}
                if r.status_code >= 400 and "tools" in payload:
                    payload.pop("tools", None)
                    r = await client.post(url, json=payload)
                    data = r.json() if r.content else {}

                if r.status_code == 200:
                    text = "".join(
                        p.get("text", "")
                        for c in data.get("candidates", [])
                        for p in c.get("content", {}).get("parts", [])
                    ).strip()
                    if text:
                        if not sources:
                            for cand in data.get("candidates", []):
                                gm = cand.get("groundingMetadata") or {}
                                for ch in (gm.get("groundingChunks") or [])[:4]:
                                    w = ch.get("web") or {}
                                    if w.get("title") and w.get("uri"):
                                        sources.append({"title": str(w["title"])[:85], "url": str(w["uri"])})
                        final_src = web_src if web_ctx else ("gemini-vision" if has_media else ("google-grounding" if sources else "gemini"))
                        resp_obj = {
                            "text": clean_output(text),
                            "lang": lang,
                            "search_query": search_q,
                            "web_used": bool(web_ctx or sources),
                            "vision_used": has_media,
                            "source": final_src,
                            "sources": sources[:4],
                            "model_used": mdl,
                            "cached": False,
                        }
                        if cache_key:
                            cache_set(cache_key, resp_obj, 600 if use_web else 5400)
                        return resp_obj
                last_status = r.status_code
                last_err = data
            except Exception as exc:
                last_status = 502
                last_err = str(exc)

    raise HTTPException(status_code=last_status, detail=last_err or "All Gemini models failed")
