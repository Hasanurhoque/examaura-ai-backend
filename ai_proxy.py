from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
import os, re, time, hashlib, httpx

APP_START_TS = time.time()
app = FastAPI(title="ExamAura Co-Pilot Proxy (v35 - Verified Lufiya UI + Universal Brain + Playable WAV TTS)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Smart in-memory TTL cache (instant repeat answers + saves Gemini quota)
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
    r"\b(ki|kemon|keno|korte|koro|korbo|kotha|valo|bhalo|ache|achhe|diche|dichhe|amar|tomar|"
    r"apni|ekta|akta|thik|hoy|hobe|parbo|parben|dekho|bolun|bolo|kivabe|kobe|kothay|jante|"
    r"chai|pari|hoye|jao|asho|ami|tui|tumi|sob|onek|khub|puro|shuru|shes|naki|ar|aro|ebong|"
    r"kintu|tahole|mane|bujhte|bujhi|bujhlam|dorkar|jokhon|tokhon|jeno|kono|ei|oi|ajker|"
    r"ekhon|bortoman|khobor|taza|abohaowa|kaje|lagbe|dao|debo|dile|korle|bolte)\b",
    re.I,
)

HINGLISH_RE = re.compile(
    r"\b(kya|kaise|kyun|kahan|kab|kaun|hai|hain|tha|thi|hoga|karna|karo|batao|bataiye|"
    r"samjhao|mujhe|mera|tera|aap|tum|bahut|accha|theek|chahiye|nahi|lekin|agar|toh|aaj|"
    r"kal|abhi|samajh|yaad|padhai|sawal|jawab)\b",
    re.I,
)

LIVE_WEB_RE = re.compile(
    r"\b(latest|current|today|now|recent|breaking|live|2025|2026|2027|election|vote|poll|"
    r"cm|chief\s*minister|chif\s*minister|chifminister|pm|prime\s*minister|president|governor|cabinet|minister|electio|vote|seat|score|match|"
    r"ipl|cricket|football|world cup|olympics|medal|price|rate|repo rate|gold|petrol|rupee|"
    r"news|update|headline|who is|current affairs|notification|vacancy|admit card|result|"
    r"cutoff|exam date|ssc|rrb|ntpc|upsc|wbpsc|budget|rbi|isro|drdo|nobel|award|weather|"
    r"kobe|ekhon|ajker|bortoman|khobor|taza|abohaowa|sarkari|modi|mamata)\b",
    re.I,
)

NEWS_RE = re.compile(
    r"\b(news|headline|breaking|current affairs|today|ajker|khobor|taza|election|update|match|score|ipl|budget|notification)\b",
    re.I,
)

def detect_lang(text: str) -> str:
    s = (text or "").strip()
    if re.search(r"[\u0980-\u09FF]", s):
        return "bn"
    if re.search(r"[\u0900-\u097F]", s):
        return "hi"
    if len(BANGLISH_RE.findall(s)) >= 2 or (len(s.split()) <= 5 and BANGLISH_RE.search(s)):
        return "bn_latn"
    if len(HINGLISH_RE.findall(s)) >= 2:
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

async def fetch_google_news_rss(client: httpx.AsyncClient, query: str, lang: str) -> tuple[str, list[dict]]:
    is_bn = lang in ("bn", "bn_latn")
    hl = "bn" if is_bn else "en-IN"
    ceid = "IN:bn" if is_bn else "IN:en"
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

async def fetch_live_web_context(query: str, lang: str = "en") -> tuple[str, str, list[dict]]:
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    is_news = bool(NEWS_RE.search(query or ""))
    sources: list[dict] = []

    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        # Layer 1: Tavily Search API (Best live web + news search)
        if tavily_key:
            try:
                payload = {
                    "api_key": tavily_key,
                    "query": query[:240],
                    "max_results": 5,
                    "search_depth": "basic",
                    "include_answer": True,
                }
                if is_news:
                    payload["topic"] = "news"
                r = await client.post("https://api.tavily.com/search", json=payload)
                if r.status_code == 200:
                    data = r.json()
                    lines = []
                    if data.get("answer"):
                        lines.append(f"Direct Summary: {data['answer']}")
                    for it in (data.get("results") or [])[:5]:
                        ti = (it.get("title") or "").strip()
                        co = (it.get("content") or "").strip()
                        u = (it.get("url") or "").strip()
                        if co:
                            lines.append(f"- {ti}: {co[:340]}")
                        if ti and u:
                            sources.append({"title": ti[:85], "url": u})
                    if lines:
                        return "\n".join(lines[:6]), "tavily", sources[:4]
            except Exception:
                pass

        # Layer 2: Serper.dev Google Search
        if serper_key:
            try:
                r = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": query[:200], "gl": "in", "num": 5},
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

        # Layer 3: Google News RSS (India EN + Bangla — zero-key, ultra reliable for news/CA)
        if is_news:
            rss_ctx, rss_srcs = await fetch_google_news_rss(client, query, lang)
            if rss_ctx:
                return rss_ctx, "google-news-rss", rss_srcs

        # Layer 4: DuckDuckGo HTML Search (real web snippets, zero-key)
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

        # Layer 5: Google News RSS fallback even for non-news live queries
        rss_ctx, rss_srcs = await fetch_google_news_rss(client, query, lang)
        if rss_ctx:
            return rss_ctx, "google-news-rss", rss_srcs

        # Layer 6: DuckDuckGo Instant Answer API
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
        "version": "v35",
        "uptime_sec": int(time.time() - APP_START_TS),
    }

@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v35",
        "vision_enabled": True,
        "lufiya_nlu": True,
        "tts_wav": True,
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
            "bn_latn": "STRICT LANGUAGE: The user wrote in Romanized Bengali (Banglish). Reply 100% in natural Romanized Bengali using Latin letters. Do NOT switch to Bengali script or full English.",
            "hi": "STRICT LANGUAGE: Reply 100% in natural Devanagari Hindi.",
            "hi_latn": "STRICT LANGUAGE: The user wrote in Romanized Hindi (Hinglish). Reply 100% in natural Romanized Hindi using Latin letters.",
            "en": "STRICT LANGUAGE: Reply 100% in clear, natural Indian English without mixing Bengali or Hindi.",
        }[lang]

    use_web = (not has_media) and needs_live_web(req.prompt, req.force_web, req.mode)

    # Check Smart Cache for single-turn or identical text prompts without attachments
    cache_key = ""
    if not has_media and len(req.history or []) <= 2:
        raw_k = f"{req.mode}|{lang}|{use_web}|{(req.prompt or '').strip().lower()}"
        cache_key = hashlib.sha256(raw_k.encode("utf-8")).hexdigest()[:24]
        cached_val = cache_get(cache_key)
        if cached_val:
            return {**cached_val, "cached": True}

    today_str = datetime.now().strftime("%A, %B %d, %Y")
    web_ctx, web_src, sources = ("", "none", [])
    if use_web:
        web_ctx, web_src, sources = await fetch_live_web_context(req.prompt, lang)

    mode_boost = {
        "exam": "EXAM MODE: Give crisp exam-ready answer first, step-by-step math/logic verification, elimination trick, and common negative-marking trap.",
        "web": "LIVE WEB MODE: Synthesize the latest verified facts with clear dates and bullet points.",
        "code": "CODE MODE: Provide clean, copy-paste-ready runnable code with concise explanation and edge-case tips.",
        "bangla": "BANGLA TUTOR MODE: Explain warmly in natural Bengali with easy real-life examples.",
        "tutor": "UNIVERSAL PRO MODE: Give the direct answer first, structured with clear headings/bullets, step-by-step math when needed, and practical clarity.",
    }.get(req.mode, "")

    web_block = (
        f"\n\nLIVE WEB SEARCH RESULTS ({web_src}, fetched on {today_str}):\n{web_ctx}\n"
        "Prioritize these verified live results and mention dates clearly."
        if web_ctx else ""
    )
    acc_rule = (
        f"CURRENT DATE: {today_str}. Never claim the current year is 2024 or any past year. "
        "Verify all math calculations step-by-step before stating the final answer. "
        "Never invent facts, dates, or citations; if data is unavailable, state it honestly."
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
                        # Extract Google Search grounding URLs if Gemini returned them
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
                            "web_used": bool(web_ctx or sources),
                            "vision_used": has_media,
                            "source": final_src,
                            "sources": sources[:4],
                            "model_used": mdl,
                            "cached": False,
                            "agent_commands_enabled": True,
                            "bilingual_analysis": True,
                            "subject_breakdown": True,
                            "auto_translate": True,
                            "role_guard": True,
                            "source_guard": True,
                            "translation_cache": True,
                            "idempotency_ready": True,
                            "copilot_tools": True,
                            "lufiya_voice": True,
                            "agent_actions": [],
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


class TtsReq(BaseModel):
    text: str
    lang: str = "auto"

class LufiyaReq(BaseModel):
    text: str
    role: str = "student"
    current_view: str = "student"
    current_tab: str = "home"
    stats: dict = {}
    history: list = []

TTS_CACHE: dict[str, tuple[float, bytes, str]] = {}

def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    import struct
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    data_size = len(pcm_bytes)
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", riff_size, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample,
        b"data", data_size,
    )
    return header + pcm_bytes

def _extract_json_obj(raw: str) -> dict:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    import json as _json
    try:
        obj = _json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try:
                obj = _json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}

@app.post("/api/ai/lufiya")
async def lufiya_brain(req: LufiyaReq):
    user_text = (req.text or "").strip()[:1200]
    if not user_text:
        raise HTTPException(status_code=400, detail="Text is required")

    lang = detect_lang(user_text)
    role = "admin" if (req.role or "").strip().lower() == "admin" else "student"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured")

    lang_rule = {
        "bn": "Reply in natural, warm Bengali script (বাংলা).",
        "bn_latn": "Reply in natural, warm Romanized Bengali (Banglish, Latin letters ONLY, e.g. 'Thik ache, dark mode chalu kore dilam!').",
        "hi": "Reply in natural, warm Hindi Devanagari (हिन्दी).",
        "hi_latn": "Reply in natural, warm Hinglish (Latin letters ONLY).",
        "en": "Reply in clear, warm Indian English.",
    }.get(lang, "Match the user's exact language and script.")

    stats_str = str(req.stats or {})[:350]
    sys_prompt = f"""You are Lufiya, the smart, warm voice & command AI assistant built into ExamAura Pro (Indian competitive exam prep platform: SSC, Railways, WBPSC, Banking, UPSC).
Your job is to understand EVERYTHING the user says — even with voice-recognition typos, informal Bangla/Banglish/Hindi/English slang, indirect requests, or multi-step instructions — and output STRICT JSON ONLY.

User role: {role}
Current screen: view={req.current_view}, tab={req.current_tab}
User live stats: {stats_str}
Language rule: {lang_rule}

Allowed actions (output ONLY from this list):
- {{"action":"set_theme","theme":"dark"|"light","label":"...","safeInstant":true,"adminOnly":false}}
- {{"action":"nav","tab":"home"|"live"|"free"|"series"|"chapter"|"pyq"|"dailyquiz"|"study"|"chat"|"dest"|"toppers"|"mistakes"|"saved"|"history"|"rank"|"drawer"|"ai_studio","label":"...","safeInstant":true,"adminOnly":false}}
- {{"action":"run_analysis","scope":"student"|"platform_and_student","label":"Bilingual Analysis","safeInstant":true,"adminOnly":false}}
- {{"action":"undo","label":"Undo last action","safeInstant":true,"adminOnly":false}}
- Admin-only actions (ONLY include if user role is admin):
  - {{"action":"nav","tab":"admin_stats"|"admin_tests"|"admin_users"|"admin_content"|"admin_chat"|"admin_settings","label":"...","safeInstant":true,"adminOnly":true}}
  - {{"action":"set_ticker","text":"<notice text>","label":"Publish Notice","safeInstant":false,"adminOnly":true}}
  - {{"action":"clear_ticker","label":"Turn OFF Notice","safeInstant":false,"adminOnly":true}}
  - {{"action":"grant_pro","email":"<email>","days":30,"label":"Grant PRO Pass","safeInstant":false,"adminOnly":true}}
  - {{"action":"create_draft_mcqs","count":10,"topic":"<topic>","label":"Create Draft MCQs","safeInstant":false,"adminOnly":true}}
  - {{"action":"open_admin_queue","label":"Open Admin UTR Queue","safeInstant":true,"adminOnly":true}}

Routing rules:
1. If the user gives a website command (even indirectly like "chokhe alo lagche screen kalo koro" -> set_theme dark, "amar bhul proshno dekhao" -> nav mistakes, "typing practice korbo" -> nav dest, "ajker news/current affairs porbo" -> nav study, "leaderboard/rank dekhao" -> nav rank, "score analysis koro" -> run_analysis, "home e jao" -> nav home, "mock test debo" -> nav live or series), return the matching actions in "actions", set "needs_full_ai": false, and write a short friendly spoken confirmation in "reply" (1-2 sentences).
2. If the user asks a quick conversational greeting ("hi lufiya", "kemon acho", "tumi ki korte paro"), reply warmly in 1-2 short sentences with "actions": [] and "needs_full_ai": false.
3. If the user asks a study doubt, GK/current affairs question, math/reasoning problem, coding question, or detailed explanation (e.g. "Article 21 ki?", "ajker match ke jitlo?", "SSC CGL syllabus ki?", "Python loop bojhao"), set "needs_full_ai": true, "actions": [], and put a brief transition in "reply" (or a concise answer if simple).
4. If the user wants BOTH an action AND a question, include the actions AND set "needs_full_ai": true.
5. If unclear/ambiguous command, provide 2-3 helpful clickable items in "suggestions" with the same action schema.

Return ONLY valid JSON with exact keys:
{{"reply":"string","actions":[],"needs_full_ai":false,"suggestions":[]}}"""

    contents = []
    for h in (req.history or [])[-4:]:
        if isinstance(h, dict) and h.get("text"):
            r_name = "model" if h.get("role") in ("ai", "model") else "user"
            contents.append({"role": r_name, "parts": [{"text": str(h["text"])[:400]}]})
    contents.append({"role": "user", "parts": [{"text": user_text}]})

    payload = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 650,
            "responseMimeType": "application/json",
        },
    }

    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    async with httpx.AsyncClient(timeout=22.0) as client:
        for mdl in models:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
                r = await client.post(url, json=payload)
                if r.status_code != 200:
                    continue
                data = r.json()
                parts = (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
                raw_txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                parsed = _extract_json_obj(raw_txt)
                if parsed:
                    actions = parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
                    # Enforce role boundary on server side!
                    safe_actions = [a for a in actions if isinstance(a, dict) and a.get("action") and (role == "admin" or not a.get("adminOnly"))]
                    suggestions = parsed.get("suggestions") if isinstance(parsed.get("suggestions"), list) else []
                    safe_sugg = [s for s in suggestions if isinstance(s, dict) and (role == "admin" or not s.get("adminOnly"))][:3]
                    return {
                        "reply": str(parsed.get("reply") or "").strip(),
                        "actions": safe_actions,
                        "needs_full_ai": bool(parsed.get("needs_full_ai", False)),
                        "suggestions": safe_sugg,
                        "lang": lang,
                        "model_used": mdl,
                    }
            except Exception:
                continue

    raise HTTPException(status_code=503, detail="Lufiya NLU busy; falling back to standard AI")

@app.post("/api/ai/tts")
async def synthesize_tts(req: TtsReq):
    from fastapi.responses import Response
    clean_text = re.sub(r"\s+", " ", (req.text or "").strip())[:1000]
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text is required for TTS")

    lang = (req.lang or "auto").strip().lower()
    if lang == "auto":
        lang = "bn-IN" if re.search(r"[\u0980-\u09FF]", clean_text) else "en-IN"

    cache_key = hashlib.sha256(f"v34|{lang}|{clean_text}".encode("utf-8")).hexdigest()[:24]
    cached = TTS_CACHE.get(cache_key)
    if cached and time.time() < cached[0]:
        return Response(content=cached[1], media_type=cached[2])

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            tts_models = ["gemini-2.5-flash-preview-tts"]
            async with httpx.AsyncClient(timeout=25.0) as client:
                for mdl in tts_models:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
                    payload = {
                        "contents": [{"role": "user", "parts": [{"text": f"Speak this naturally, clearly, and warmly like a friendly human assistant in {lang} without adding extra commentary:\n{clean_text}"}]}],
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "speechConfig": {
                                "voiceConfig": {
                                    "prebuiltVoiceConfig": {"voiceName": "Aoede"}
                                }
                            }
                        }
                    }
                    r = await client.post(url, json=payload)
                    if r.status_code == 200:
                        data = r.json()
                        for cand in data.get("candidates", []):
                            for part in (cand.get("content") or {}).get("parts", []):
                                inline = part.get("inlineData") or {}
                                if inline.get("data"):
                                    import base64
                                    raw_audio = base64.b64decode(inline["data"])
                                    mime = (inline.get("mimeType") or "audio/L16;codec=pcm;rate=24000").lower()
                                    # Convert raw PCM L16 into standard RIFF/WAV so Chrome/Android <audio> plays cleanly!
                                    if "pcm" in mime or "l16" in mime or not raw_audio.startswith((b"RIFF", b"ID3", b"\xff\xfb", b"OggS")):
                                        rate_m = re.search(r"rate=(\d+)", mime)
                                        sr = int(rate_m.group(1)) if rate_m else 24000
                                        raw_audio = _pcm_to_wav(raw_audio, sample_rate=sr)
                                        mime = "audio/wav"
                                    if len(TTS_CACHE) > 80:
                                        TTS_CACHE.pop(next(iter(TTS_CACHE)))
                                    TTS_CACHE[cache_key] = (time.time() + 1800, raw_audio, mime)
                                    return Response(content=raw_audio, media_type=mime)
        except Exception:
            pass

    raise HTTPException(status_code=503, detail="Cloud neural audio unavailable; use client fallback")
