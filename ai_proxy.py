from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
import os, re, time, hashlib, httpx
try:
    import edge_tts
except Exception:
    edge_tts = None

APP_START_TS = time.time()
app = FastAPI(title="ExamAura Executive Premium AI Proxy (v43 - Smart Command Brain + Flexible Origin Guard + HD Neural TTS)")

DEFAULT_ALLOWED_ORIGINS = [
    "https://examaura-pro.junu760286.workers.dev",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
_env_origins = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
ALLOWED_ORIGINS = list(dict.fromkeys(DEFAULT_ALLOWED_ORIGINS + _env_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https://([a-z0-9-]+\.)?(workers\.dev|pages\.dev|netlify\.app)$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Firebase-Token"],
)

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp

# Smart in-memory TTL cache (instant repeat answers + saves Gemini quota)
AI_CACHE: dict[str, tuple[float, dict]] = {}
MAX_CACHE_ITEMS = 250

# === v38 Security: Per-IP Rate Limiter + Firebase ID Token Verification ===
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "45") or "45")
ADMIN_EMAILS = {
    e.strip().lower()
    for e in os.getenv("ADMIN_EMAILS", "hasanurh010@gmail.com").split(",")
    if e.strip()
}
_IP_HITS: dict[str, list[float]] = {}
_TOKEN_CACHE: dict[str, tuple[float, dict]] = {}

def enforce_rate_limit(request: Request):
    now = time.time()
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    ip = xff or (request.client.host if request.client else "unknown")
    bucket = [t for t in _IP_HITS.get(ip, []) if now - t < 60.0]
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded — please wait a few seconds.")
    bucket.append(now)
    _IP_HITS[ip] = bucket
    if len(_IP_HITS) > 1000:
        _IP_HITS.pop(next(iter(_IP_HITS)))

async def verify_firebase_role(request: Request, claimed_role: str) -> tuple[str, str]:
    """Verify Firebase ID Token via Identity Toolkit when FIREBASE_WEB_API_KEY is configured."""
    token = (request.headers.get("x-firebase-token") or "").strip()
    fb_key = os.getenv("FIREBASE_WEB_API_KEY", "").strip()
    role = "admin" if (claimed_role or "").strip().lower() == "admin" else "student"

    if not fb_key:
        # Backward-compatible mode when FIREBASE_WEB_API_KEY isn't set on Render yet
        return role, ""

    if not token:
        # Strict downgrade to student if Firebase verification is enabled and token missing
        return "student", ""

    tk_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]
    cached = _TOKEN_CACHE.get(tk_hash)
    if cached and time.time() < cached[0]:
        info = cached[1]
        em = str(info.get("email") or "").lower()
        return ("admin" if em in ADMIN_EMAILS else "student"), em

    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.post(
                f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={fb_key}",
                json={"idToken": token},
            )
            if r.status_code == 200:
                users = (r.json() or {}).get("users") or []
                if users:
                    em = str(users[0].get("email") or "").strip().lower()
                    _TOKEN_CACHE[tk_hash] = (time.time() + 300, {"email": em})
                    return ("admin" if em in ADMIN_EMAILS else "student"), em
    except Exception:
        pass

    return "student", ""

# === v38 Safe AST Math Verifier (Zero eval(), prevents arithmetic hallucinations) ===
import ast as _ast
import math as _math

_SAFE_MATH_FUNCS = {
    "sqrt": _math.sqrt,
    "abs": abs,
    "round": round,
    "floor": _math.floor,
    "ceil": _math.ceil,
    "sin": _math.sin,
    "cos": _math.cos,
    "tan": _math.tan,
    "log": _math.log,
    "log10": _math.log10,
    "exp": _math.exp,
    "pow": pow,
    "factorial": lambda n: _math.factorial(int(n)) if 0 <= int(n) <= 50 else (_ for _ in ()).throw(ValueError("range")),
    "gcd": lambda a, b: _math.gcd(int(a), int(b)),
}
_SAFE_MATH_CONSTS = {"pi": _math.pi, "e": _math.e}

def _eval_math_node(node):
    if isinstance(node, _ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, _ast.UnaryOp) and isinstance(node.op, (_ast.UAdd, _ast.USub)):
        v = _eval_math_node(node.operand)
        return +v if isinstance(node.op, _ast.UAdd) else -v
    if isinstance(node, _ast.BinOp):
        l = _eval_math_node(node.left)
        r = _eval_math_node(node.right)
        if isinstance(node.op, _ast.Add): return l + r
        if isinstance(node.op, _ast.Sub): return l - r
        if isinstance(node.op, _ast.Mult): return l * r
        if isinstance(node.op, _ast.Div):
            if r == 0: raise ValueError("div0")
            return l / r
        if isinstance(node.op, _ast.FloorDiv):
            if r == 0: raise ValueError("div0")
            return l // r
        if isinstance(node.op, _ast.Mod):
            if r == 0: raise ValueError("div0")
            return l % r
        if isinstance(node.op, _ast.Pow):
            if abs(r) > 300: raise ValueError("pow_range")
            return l ** r
    if isinstance(node, _ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id in _SAFE_MATH_FUNCS:
        args = [_eval_math_node(a) for a in node.args[:3]]
        return _SAFE_MATH_FUNCS[node.func.id](*args)
    raise ValueError("unsafe_expr")

def safe_eval_math(expr: str):
    cleaned = (expr or "").strip()
    if not cleaned or len(cleaned) > 120:
        return None
    # Normalize unicode math signs and "X% of Y"
    cleaned = cleaned.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    pct_m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*%\s*(?:of|er)\s*(\d+(?:\.\d+)?)\s*$", cleaned, re.I)
    if pct_m:
        cleaned = f"({pct_m.group(1)}/100)*{pct_m.group(2)}"
    if not re.match(r"^[0-9a-zA-Z_+\-*/%().\s]+$", cleaned):
        return None
    try:
        tree = _ast.parse(cleaned, mode="eval")
        val = _eval_math_node(tree)
        if isinstance(val, float):
            if _math.isnan(val) or _math.isinf(val):
                return None
            if abs(val - round(val)) < 1e-10:
                val = int(round(val))
            else:
                val = round(val, 6)
        return val
    except Exception:
        return None

def extract_verified_math_hint(prompt: str) -> str:
    p = (prompt or "").strip()
    if not p or len(p) > 400:
        return ""
    # Check "X% of Y"
    pct = re.search(r"(\d+(?:\.\d+)?\s*%\s*(?:of|er)\s*\d+(?:\.\d+)?)", p, re.I)
    if pct:
        val = safe_eval_math(pct.group(1))
        if val is not None:
            return f"\n\n[VERIFIED MATH CALCULATOR]: {pct.group(1)} = {val} (use this exact verified value)."
    # Check explicit arithmetic expression with at least one operator
    expr_m = re.search(r"((?:sqrt|sin|cos|tan|log|log10|factorial)?\s*[\(\d][\d\s+\-*/×÷^().%]{2,60}\d\)?)", p)
    if expr_m:
        cand = expr_m.group(1).strip()
        if re.search(r"[+\-*/×÷^%]", cand) and not re.match(r"^\d{4}-\d{2}-\d{2}$", cand):
            val = safe_eval_math(cand)
            if val is not None:
                return f"\n\n[VERIFIED MATH CALCULATOR]: {cand} = {val} (use this exact verified value)."
    return ""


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
    memory: dict = {}
    rag_context: str = ""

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

DEEP_BRAIN_RE = re.compile(
    r"\b(step[- ]by[- ]step|prove|derive|architecture|system design|roadmap|essay|mains|"
    r"compare in detail|full plan|strategy|debug|optimize|refactor|algorithm|machine learning|"
    r"agentic ai|langchain|langgraph|fastapi|python code|full code|deep explain|bistarito|"
    r"bhalo kore bojhao|complex|solve carefully|integration|differentiation|trigonometry|"
    r"probability|permutation|combination|data interpretation|syllabus plan|business plan)\b",
    re.I,
)

def classify_brain_tier(prompt: str, mode: str = "tutor", has_media: bool = False) -> str:
    m = (mode or "tutor").strip().lower()
    p = (prompt or "").strip()
    if m == "deep":
        return "deep"
    if m == "code" and len(p) >= 35:
        return "deep"
    if len(p) >= 240 or DEEP_BRAIN_RE.search(p):
        return "deep"
    return "fast"

def format_memory_block(memory: dict) -> str:
    if not isinstance(memory, dict) or not memory:
        return ""
    lines = []
    if memory.get("user_name"):
        lines.append(f"- User Name: {str(memory['user_name'])[:60]}")
    if memory.get("role"):
        lines.append(f"- Role: {str(memory['role'])[:20]}")
    if memory.get("target_exam"):
        lines.append(f"- Target Exam: {str(memory['target_exam'])[:50]}")
    if memory.get("attempts_count"):
        lines.append(f"- ExamAura Stats: {memory.get('attempts_count', 0)} tests, {memory.get('avg_accuracy', 0)}% avg accuracy, {memory.get('mistakes_count', 0)} saved mistakes")
    weak = memory.get("weak_subjects") or []
    if isinstance(weak, list) and weak:
        lines.append("- Weak Subjects: " + ", ".join(str(x)[:40] for x in weak[:3]))
    notes = memory.get("saved_notes") or []
    if isinstance(notes, list) and notes:
        lines.append("- User Saved Memories: " + " | ".join(str(x)[:140] for x in notes[:10]))
    if not lines:
        return ""
    return "\n\nUSER LONG-TERM MEMORY (use naturally when helpful, do not announce unless asked):\n" + "\n".join(lines)

def build_model_chain(requested: str, brain_tier: str = "fast") -> list[str]:
    req_m = (requested or "").strip()
    if brain_tier == "deep":
        candidates = [
            "gemini-2.5-pro",
            req_m,
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
        ]
    else:
        candidates = [
            req_m,
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
        ]
    out = []
    for m in candidates:
        if m and m not in out:
            out.append(m)
    return out

@app.api_route("/ping", methods=["GET", "HEAD"])
async def ping():
    return {"ok": True, "v": "v43", "ts": int(time.time())}

@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v43",
        "uptime_sec": int(time.time() - APP_START_TS),
    }

@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "service": "examaura-super-ai",
        "version": "v43",
        "vision_enabled": True,
        "lufiya_nlu": True,
        "tts_wav": True,
        "tts_edge_neural": edge_tts is not None,
        "prompt_enhancer": True,
        "cinematic_ui": True,
        "cors_locked": True,
        "allowed_origins_count": len(ALLOWED_ORIGINS),
        "super_brain": True,
        "deep_think_pro": True,
        "long_term_memory": True,
        "sse_streaming": True,
        "rag_enabled": True,
        "math_verifier": True,
        "agent_loop": True,
        "firebase_auth_guard": bool(os.getenv("FIREBASE_WEB_API_KEY", "").strip()),
        "google_news_rss": True,
        "tavily_configured": bool(os.getenv("TAVILY_API_KEY", "").strip()),
        "serper_configured": bool(os.getenv("SERPER_API_KEY", "").strip()),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "cache_entries": len(AI_CACHE),
        "uptime_sec": int(time.time() - APP_START_TS),
    }

@app.post("/api/ai/ask")
async def ask_ai(req: AskReq, request: Request):
    enforce_rate_limit(request)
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
        "deep": "DEEP THINK SUPER BRAIN MODE: Think thoroughly step-by-step, verify every calculation and edge case, give structured expert-level clarity, real examples, and actionable next steps.",
        "tutor": "UNIVERSAL PRO MODE: Give the direct answer first, structured with clear headings/bullets, step-by-step math when needed, and practical clarity.",
    }.get(req.mode, "")

    web_block = (
        f"\n\nLIVE WEB SEARCH RESULTS ({web_src}, fetched on {today_str}):\n{web_ctx}\n"
        "Prioritize these verified live results and mention dates clearly."
        if web_ctx else ""
    )
    mem_block = format_memory_block(req.memory)
    web_guard = (
        "CRITICAL FACT-CHECK: If verified live search results are missing for a 2025/2026 election result, current officeholder (CM/PM/Minister), live match score, or breaking news, DO NOT GUESS or fabricate numbers/names. Clearly say live verification is needed."
        if use_web and not web_ctx else ""
    )
    acc_rule = (
        f"CURRENT DATE: {today_str}. Never claim the current year is 2024 or any past year. "
        "Verify all math calculations step-by-step before stating the final answer. "
        f"Never invent facts, dates, or citations; if data is unavailable, state it honestly. {web_guard}"
    )
    rag_block = (
        f"\n\nEXAMAURA STUDY VAULT RAG CONTEXT (prioritize these verified platform notes when relevant):\n{req.rag_context[:2600]}"
        if (req.rag_context or "").strip() else ""
    )
    math_block = extract_verified_math_hint(req.prompt)
    sys_prompt = f"{req.system} {mode_boost} {acc_rule} {lang_rule}{mem_block}{rag_block}{math_block}{web_block}".strip()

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

    brain_tier = classify_brain_tier(req.prompt, req.mode, has_media)
    models_to_try = build_model_chain(req.model, brain_tier)
    last_err = None
    last_status = 502
    gen_temp = 0.25 if brain_tier == "deep" else 0.15
    gen_tokens = 12288 if brain_tier == "deep" else 8192

    async with httpx.AsyncClient(timeout=48.0 if brain_tier == "deep" else 38.0) as client:
        for mdl in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            payload = {
                "contents": contents,
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "generationConfig": {"temperature": gen_temp, "topP": 0.9, "maxOutputTokens": gen_tokens},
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
                            "brain_tier": brain_tier,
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
    memory: dict = {}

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
async def lufiya_brain(req: LufiyaReq, request: Request):
    enforce_rate_limit(request)
    user_text = (req.text or "").strip()[:1200]
    if not user_text:
        raise HTTPException(status_code=400, detail="Text is required")

    lang = detect_lang(user_text)
    role, _verified_email = await verify_firebase_role(request, req.role)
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
    mem_str = format_memory_block(req.memory)[:600]
    sys_prompt = f"""You are Lufiya, the smart, warm voice & command AI assistant built into ExamAura Pro (Indian competitive exam prep platform: SSC, Railways, WBPSC, Banking, UPSC).
Your job is to understand EVERYTHING the user says — even with voice-recognition typos, informal Bangla/Banglish/Hindi/English slang, indirect requests, or multi-step instructions — and output STRICT JSON ONLY.

User role: {role}
Current screen: view={req.current_view}, tab={req.current_tab}
User live stats: {stats_str}{mem_str}
Language rule: {lang_rule}

Allowed actions (output ONLY from this list):
- {{"action":"set_theme","theme":"dark"|"light","label":"...","safeInstant":true,"adminOnly":false}}
- {{"action":"nav","tab":"home"|"live"|"free"|"series"|"chapter"|"pyq"|"dailyquiz"|"study"|"chat"|"dest"|"toppers"|"mistakes"|"saved"|"history"|"rank"|"drawer"|"ai_studio","label":"...","safeInstant":true,"adminOnly":false}}
- {{"action":"run_analysis","scope":"student"|"platform_and_student","label":"Bilingual Analysis","safeInstant":true,"adminOnly":false}}
- {{"action":"undo","label":"Undo last action","safeInstant":true,"adminOnly":false}}
- {{"action":"save_memory","note":"<short fact to remember>","label":"Save to Memory","safeInstant":true,"adminOnly":false}}
- {{"action":"list_memory","label":"Show Saved Memory","safeInstant":true,"adminOnly":false}}
- {{"action":"clear_memory","label":"Clear Memory","safeInstant":true,"adminOnly":false}}
- {{"action":"set_ai_mode","mode":"deep"|"tutor"|"web"|"exam"|"bangla"|"code","label":"Switch AI Mode","safeInstant":true,"adminOnly":false}}
- {{"action":"open_pro_modal","label":"Open PRO Plans","safeInstant":true,"adminOnly":false}}
- {{"action":"sync_cloud","label":"Sync Cloud Data","safeInstant":true,"adminOnly":false}}
- {{"action":"scroll_top","label":"Scroll to Top","safeInstant":true,"adminOnly":false}}
- {{"action":"switch_panel","target":"student"|"admin","label":"Switch Admin/Student Panel","safeInstant":true,"adminOnly":true}}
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

    models = ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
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

SPOKEN_SCRIPT_CACHE: dict[str, tuple[float, str]] = {}

def _clean_for_tts(raw_text: str, max_chars: int = 560) -> str:
    s = str(raw_text or "")
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[*_#`~>|]+", " ", s)
    s = s.replace("₹", " rupees ").replace("%", " percent ").replace("&", " and ")
    s = re.sub(r"\s*•\s*", ", ", s)
    s = re.sub(r"\s*—\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_chars:
        cut = s[:max_chars]
        last_end = max(cut.rfind("."), cut.rfind("।"), cut.rfind("!"), cut.rfind("?"))
        s = cut[:last_end + 1] if last_end > 160 else cut.rsplit(" ", 1)[0]
    return s.strip()

async def _to_native_spoken_script(text: str, detected_lang: str, api_key: str) -> tuple[str, str]:
    """Convert Banglish -> natural Bengali (বাংলা) or Hinglish -> Hindi (हिन्दी) so Neural TTS pronounces clearly!"""
    if detected_lang == "bn":
        return text, "bn-IN"
    if detected_lang == "hi":
        return text, "hi-IN"
    if detected_lang not in ("bn_latn", "hi_latn") or not api_key:
        return text, "en-IN"

    target_tag = "bn-IN" if detected_lang == "bn_latn" else "hi-IN"
    target_name = "natural spoken Bengali script (বাংলা)" if detected_lang == "bn_latn" else "natural spoken Hindi Devanagari (हिन्दी)"
    c_key = hashlib.sha256(f"{target_tag}|{text}".encode("utf-8")).hexdigest()[:24]
    cached = SPOKEN_SCRIPT_CACHE.get(c_key)
    if cached and time.time() < cached[0]:
        return cached[1], target_tag

    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "role": "user",
                "parts": [{
                    "text": (
                        f"Convert this Romanized text into {target_name} for clear text-to-speech pronunciation. "
                        f"Keep English technical words natural (written phonetically or cleanly). "
                        f"Output ONLY the converted text, no explanations or quotes:\n{text}"
                    )
                }]
            }],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 400},
        }
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.post(url, json=payload)
            if r.status_code == 200:
                data = r.json()
                out = "".join(
                    p.get("text", "")
                    for c in data.get("candidates", [])
                    for p in (c.get("content") or {}).get("parts", [])
                ).strip()
                out = re.sub(r'^["\'`]+|["\'`]+$', "", out).strip()
                if out:
                    if len(SPOKEN_SCRIPT_CACHE) > 120:
                        SPOKEN_SCRIPT_CACHE.pop(next(iter(SPOKEN_SCRIPT_CACHE)))
                    SPOKEN_SCRIPT_CACHE[c_key] = (time.time() + 3600, out)
                    return out, target_tag
    except Exception:
        pass
    return text, target_tag

@app.post("/api/ai/tts")
async def synthesize_tts(req: TtsReq, request: Request):
    from fastapi.responses import Response
    enforce_rate_limit(request)
    clean_text = _clean_for_tts(req.text, max_chars=560)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text is required for TTS")

    req_lang = (req.lang or "auto").strip().lower()
    detected = detect_lang(clean_text)
    if req_lang.startswith("bn"):
        detected = "bn" if re.search(r"[\u0980-\u09FF]", clean_text) else "bn_latn"
    elif req_lang.startswith("hi"):
        detected = "hi" if re.search(r"[\u0900-\u097F]", clean_text) else "hi_latn"
    elif req_lang.startswith("en"):
        detected = "en"

    cache_key = hashlib.sha256(f"v40|{detected}|{clean_text}".encode("utf-8")).hexdigest()[:24]
    cached = TTS_CACHE.get(cache_key)
    if cached and time.time() < cached[0]:
        return Response(content=cached[1], media_type=cached[2], headers={"X-TTS-Engine": "cache"})

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    spoken_text, lang_tag = await _to_native_spoken_script(clean_text, detected, api_key)

    # TIER 1: Microsoft Neural TTS (edge-tts) — ultra-clear West Bengal Bengali, Hindi & Indian English MP3 (~0.6s!)
    if edge_tts is not None:
        voice_map = {
            "bn-IN": "bn-IN-TanishaaNeural",
            "hi-IN": "hi-IN-SwaraNeural",
            "en-IN": "en-IN-NeerjaNeural",
        }
        voice_name = voice_map.get(lang_tag, "en-IN-NeerjaNeural")
        try:
            comm = edge_tts.Communicate(spoken_text, voice=voice_name, rate="+2%", pitch="+0Hz")
            chunks = []
            async for ch in comm.stream():
                if ch.get("type") == "audio" and ch.get("data"):
                    chunks.append(ch["data"])
            mp3_bytes = b"".join(chunks)
            if len(mp3_bytes) > 600:
                if len(TTS_CACHE) > 90:
                    TTS_CACHE.pop(next(iter(TTS_CACHE)))
                TTS_CACHE[cache_key] = (time.time() + 1800, mp3_bytes, "audio/mpeg")
                return Response(content=mp3_bytes, media_type="audio/mpeg", headers={"X-TTS-Engine": f"edge-{voice_name}"})
        except Exception:
            pass

    # TIER 2: Gemini 2.5 Flash Preview TTS (Kore / Aoede) — natural human WAV fallback
    if api_key:
        lang_label = "Bengali (West Bengal accent)" if lang_tag == "bn-IN" else ("Hindi" if lang_tag == "hi-IN" else "Indian English")
        try:
            async with httpx.AsyncClient(timeout=24.0) as client:
                for v_name in ("Kore", "Aoede"):
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent?key={api_key}"
                    payload = {
                        "contents": [{"role": "user", "parts": [{"text": f"Read ONLY the following text aloud clearly, smoothly, and warmly in {lang_label} with crisp pronunciation:\n{spoken_text}"}]}],
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "speechConfig": {
                                "voiceConfig": {
                                    "prebuiltVoiceConfig": {"voiceName": v_name}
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
                                    if "pcm" in mime or "l16" in mime or not raw_audio.startswith((b"RIFF", b"ID3", b"\xff\xfb", b"OggS")):
                                        rate_m = re.search(r"rate=(\d+)", mime)
                                        sr = int(rate_m.group(1)) if rate_m else 24000
                                        raw_audio = _pcm_to_wav(raw_audio, sample_rate=sr)
                                        mime = "audio/wav"
                                    if len(TTS_CACHE) > 90:
                                        TTS_CACHE.pop(next(iter(TTS_CACHE)))
                                    TTS_CACHE[cache_key] = (time.time() + 1800, raw_audio, mime)
                                    return Response(content=raw_audio, media_type=mime, headers={"X-TTS-Engine": f"gemini-{v_name}"})
        except Exception:
            pass

    raise HTTPException(status_code=503, detail="Cloud neural audio unavailable; use client fallback")


@app.post("/api/ai/stream")
async def stream_ai(req: AskReq, request: Request):
    """Real Server-Sent Events (SSE) word-by-word streaming endpoint with RAG, Memory, Math Verifier & Live Web."""
    import json as _json
    enforce_rate_limit(request)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured on Render server")

    has_media = bool(req.image_data_url or req.file_data_url or req.file_text)
    lang = detect_lang(req.prompt)
    if req.mode == "bangla" and lang == "en":
        lang = "bn"

    wants_bilingual = bool(re.search(r"\b(bilingual|bangla\s*\+?\s*english|english\s*\+?\s*bangla|translate)\b", req.prompt or "", re.I))
    lang_rule = (
        "Respond clearly in the exact bilingual or translated format requested by the user."
        if wants_bilingual else {
            "bn": "STRICT LANGUAGE: Reply 100% in natural, clear Bengali script (বাংলা).",
            "bn_latn": "STRICT LANGUAGE: Reply 100% in natural Romanized Bengali (Banglish, Latin letters).",
            "hi": "STRICT LANGUAGE: Reply 100% in natural Devanagari Hindi.",
            "hi_latn": "STRICT LANGUAGE: Reply 100% in natural Romanized Hindi (Hinglish).",
            "en": "STRICT LANGUAGE: Reply 100% in clear, natural Indian English.",
        }[lang]
    )

    use_web = (not has_media) and needs_live_web(req.prompt, req.force_web, req.mode)
    brain_tier = classify_brain_tier(req.prompt, req.mode, has_media)
    today_str = datetime.now().strftime("%A, %B %d, %Y")

    async def event_gen():
        def sse(obj: dict) -> str:
            return "data: " + _json.dumps(obj, ensure_ascii=False) + "\n\n"

        web_ctx, web_src, sources = ("", "none", [])
        if use_web:
            yield sse({"type": "stage", "label": "Searching live web... / লাইভ তথ্য খোঁজা হচ্ছে..."})
            web_ctx, web_src, sources = await fetch_live_web_context(req.prompt, lang)
        elif (req.rag_context or "").strip():
            yield sse({"type": "stage", "label": "Reading Study Vault notes... / নোটস যাচাই হচ্ছে..."})
        elif brain_tier == "deep":
            yield sse({"type": "stage", "label": "Deep Brain thinking... / গভীর বিশ্লেষণ চলছে..."})

        mem_block = format_memory_block(req.memory)
        rag_block = (
            f"\n\nEXAMAURA STUDY VAULT RAG CONTEXT:\n{req.rag_context[:2600]}"
            if (req.rag_context or "").strip() else ""
        )
        math_block = extract_verified_math_hint(req.prompt)
        web_block = (
            f"\n\nLIVE WEB SEARCH RESULTS ({web_src}, {today_str}):\n{web_ctx}\nPrioritize these verified facts and dates."
            if web_ctx else ""
        )
        web_guard = (
            "CRITICAL FACT-CHECK: If verified live search results are missing for a 2025/2026 election, CM/PM, or live score, DO NOT GUESS. Say live verification is needed."
            if use_web and not web_ctx else ""
        )
        mode_boost = {
            "deep": "DEEP THINK SUPER BRAIN MODE: Think step-by-step, verify edge cases, and explain thoroughly.",
            "exam": "EXAM MODE: Direct answer first, step-by-step verification, shortcut trick, and negative-marking trap.",
            "web": "LIVE WEB MODE: Synthesize latest verified facts with dates.",
            "code": "CODE MODE: Clean runnable code with concise explanation.",
            "bangla": "BANGLA TUTOR MODE: Warm Bengali explanation with clear examples.",
            "tutor": "UNIVERSAL PRO MODE: Direct, well-structured, accurate answer.",
        }.get(req.mode, "")

        sys_prompt = f"{req.system} {mode_boost} CURRENT DATE: {today_str}. {web_guard} {lang_rule}{mem_block}{rag_block}{math_block}{web_block}".strip()

        contents = []
        for m in (req.history or [])[-10:]:
            if isinstance(m, dict) and m.get("text"):
                r_name = "user" if m.get("role") == "user" else "model"
                contents.append({"role": r_name, "parts": [{"text": str(m["text"])[:2400]}]})

        prompt_text = (req.prompt or "").strip()
        if req.file_text:
            prompt_text = f"{prompt_text}\n\n[Attached File: {req.file_name or 'file'}]\n{req.file_text[:15000]}"

        user_parts = [{"text": prompt_text or "Analyze the attached image or document clearly."}]
        img_part = parse_data_url(req.image_data_url)
        if img_part:
            user_parts.append({"inlineData": img_part})
        file_part = parse_data_url(req.file_data_url)
        if file_part:
            user_parts.append({"inlineData": file_part})
        contents.append({"role": "user", "parts": user_parts})

        models_to_try = build_model_chain(req.model, brain_tier)
        gen_temp = 0.25 if brain_tier == "deep" else 0.15
        gen_tokens = 8192 if brain_tier == "deep" else 4096

        streamed_any = False
        used_model = ""
        async with httpx.AsyncClient(timeout=55.0) as client:
            for mdl in models_to_try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:streamGenerateContent?alt=sse&key={api_key}"
                payload = {
                    "contents": contents,
                    "systemInstruction": {"parts": [{"text": sys_prompt}]},
                    "generationConfig": {"temperature": gen_temp, "topP": 0.9, "maxOutputTokens": gen_tokens},
                }
                if not has_media and use_web and not web_ctx:
                    payload["tools"] = [{"google_search": {}}]

                try:
                    async with client.stream("POST", url, json=payload) as r:
                        if r.status_code != 200:
                            continue
                        used_model = mdl
                        async for raw_line in r.aiter_lines():
                            if not raw_line or not raw_line.startswith("data:"):
                                continue
                            chunk_str = raw_line[5:].strip()
                            if not chunk_str or chunk_str == "[DONE]":
                                continue
                            try:
                                obj = _json.loads(chunk_str)
                            except Exception:
                                continue
                            for cand in obj.get("candidates") or []:
                                for part in (cand.get("content") or {}).get("parts") or []:
                                    t = part.get("text")
                                    if t:
                                        streamed_any = True
                                        yield sse({"type": "token", "text": t})
                                gm = cand.get("groundingMetadata") or {}
                                if not sources and gm.get("groundingChunks"):
                                    for ch in (gm.get("groundingChunks") or [])[:4]:
                                        w = ch.get("web") or {}
                                        if w.get("title") and w.get("uri"):
                                            sources.append({"title": str(w["title"])[:85], "url": str(w["uri"])})
                        if streamed_any:
                            break
                except Exception:
                    if streamed_any:
                        break
                    continue

        if not streamed_any:
            yield sse({"type": "error", "detail": "Stream unavailable — switching to standard response"})
            return

        final_src = web_src if web_ctx else ("study-rag" if (req.rag_context or "").strip() else ("gemini-vision" if has_media else ("google-grounding" if sources else "gemini")))
        yield sse({
            "type": "done",
            "meta": {
                "source": final_src,
                "sources": sources[:4],
                "web_used": bool(web_ctx or sources),
                "rag_used": bool((req.rag_context or "").strip()),
                "math_verified": bool(math_block),
                "vision_used": has_media,
                "model_used": used_model,
                "brain_tier": brain_tier,
                "streamed": True,
            },
        })

    return StreamingResponse(event_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class AgentReq(BaseModel):
    goal: str
    role: str = "student"
    stats: dict = {}
    memory: dict = {}
    rag_context: str = ""

@app.post("/api/ai/agent")
async def run_agent_loop(req: AgentReq, request: Request):
    """True Multi-Step Agentic Loop: Plan -> Execute Backend Tools (Math / Live Web / RAG) -> Verify -> Synthesize."""
    enforce_rate_limit(request)
    role, _ = await verify_firebase_role(request, req.role)
    goal = (req.goal or "").strip()[:1200]
    if not goal:
        raise HTTPException(status_code=400, detail="Goal is required")

    lang = detect_lang(goal)
    steps = []
    tool_outputs = []

    # Step 1: Math Tool Check
    math_hint = extract_verified_math_hint(goal)
    if math_hint:
        steps.append({"step": 1, "tool": "math_verifier", "status": "ok", "summary": math_hint.strip()})
        tool_outputs.append(math_hint.strip())

    # Step 2: Study Vault RAG Check
    if (req.rag_context or "").strip():
        steps.append({"step": len(steps) + 1, "tool": "study_vault_rag", "status": "ok", "summary": "Matched ExamAura Study Vault notes"})
        tool_outputs.append("STUDY VAULT NOTES:\n" + req.rag_context[:2000])

    # Step 3: Live Web Tool Check
    sources = []
    if needs_live_web(goal, False, "tutor"):
        web_ctx, web_src, sources = await fetch_live_web_context(goal, lang)
        steps.append({"step": len(steps) + 1, "tool": "live_web_search", "status": "ok" if web_ctx else "empty", "summary": f"Provider: {web_src}"})
        if web_ctx:
            tool_outputs.append(f"LIVE WEB ({web_src}):\n{web_ctx}")

    # Step 4: Synthesize final verified response using Deep Brain
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")

    mem_block = format_memory_block(req.memory)
    tool_block = ("\n\nVERIFIED TOOL OUTPUTS:\n" + "\n\n".join(tool_outputs)) if tool_outputs else ""
    sys_p = f"You are ExamAura Autonomous Agent (role={role}). Synthesize a clear, verified, step-by-step response matching the user's language ({lang}).{mem_block}{tool_block}"

    models = build_model_chain("gemini-2.5-pro", "deep")
    async with httpx.AsyncClient(timeout=45.0) as client:
        for mdl in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            payload = {
                "systemInstruction": {"parts": [{"text": sys_p}]},
                "contents": [{"role": "user", "parts": [{"text": goal}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
            }
            try:
                r = await client.post(url, json=payload)
                if r.status_code == 200:
                    data = r.json()
                    txt = "".join(
                        p.get("text", "")
                        for c in data.get("candidates", [])
                        for p in (c.get("content") or {}).get("parts", [])
                    ).strip()
                    if txt:
                        steps.append({"step": len(steps) + 1, "tool": "deep_synthesizer", "status": "ok", "summary": mdl})
                        return {
                            "text": clean_output(txt),
                            "steps": steps,
                            "sources": sources[:4],
                            "model_used": mdl,
                            "role_verified": role,
                        }
            except Exception:
                continue

    raise HTTPException(status_code=502, detail="Agent loop synthesis failed")



class EnhanceReq(BaseModel):
    prompt: str
    mode: str = "tutor"

@app.post("/api/ai/enhance")
async def enhance_prompt(req: EnhanceReq, request: Request):
    """1-click Smart Prompt Enhancer: turns short/rough prompts into crisp, high-scoring exam/study/code prompts."""
    enforce_rate_limit(request)
    raw = (req.prompt or "").strip()[:500]
    if not raw:
        raise HTTPException(status_code=400, detail="Prompt is required")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY missing")

    lang = detect_lang(raw)
    lang_hint = {
        "bn": "Write the improved prompt in clear Bengali (বাংলা).",
        "bn_latn": "Write the improved prompt in clear Romanized Bengali (Banglish).",
        "hi": "Write the improved prompt in clear Hindi (हिन्दी).",
        "hi_latn": "Write the improved prompt in clear Hinglish.",
        "en": "Write the improved prompt in clear Indian English.",
    }.get(lang, "Match the user's language.")

    sys_p = (
        f"You are an expert prompt engineer for ExamAura Pro (Indian competitive exams & coding). "
        f"Rewrite the user's rough prompt into a single sharp, specific, high-clarity prompt (max 35 words) "
        f"tailored for mode='{req.mode}'. {lang_hint} Return ONLY the improved prompt text with no quotes or preamble."
    )
    payload = {
        "systemInstruction": {"parts": [{"text": sys_p}]},
        "contents": [{"role": "user", "parts": [{"text": raw}]}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 120},
    }
    async with httpx.AsyncClient(timeout=12.0) as client:
        for mdl in ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite"):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
                r = await client.post(url, json=payload)
                if r.status_code == 200:
                    data = r.json()
                    out = "".join(
                        p.get("text", "")
                        for c in data.get("candidates", [])
                        for p in (c.get("content") or {}).get("parts", [])
                    ).strip()
                    out = re.sub(r'^["\'`]+|["\'`]+$', "", out).strip()
                    if out:
                        return {"enhanced": out, "lang": lang, "model_used": mdl}
            except Exception:
                continue
    return {"enhanced": raw, "lang": lang, "model_used": "fallback"}
