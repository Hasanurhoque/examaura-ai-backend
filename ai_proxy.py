from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import os, re, httpx

app = FastAPI(title="ExamAura AI Proxy (v16 - Python Live Web)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskReq(BaseModel):
    prompt: str
    system: str = ""
    model: str = "gemini-2.5-flash"
    history: list = []

def detect_lang(text: str) -> str:
    if re.search(r"[\u0980-\u09FF]", text or ""):
        return "bn"
    if re.search(r"[\u0900-\u097F]", text or ""):
        return "hi"
    return "en"

def clean_output(text: str) -> str:
    out = re.sub(r"^#{4,}\s*", "### ", text or "", flags=re.M)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()

def needs_live_web(text: str) -> bool:
    t = (text or "").lower()
    return bool(re.search(
        r"\b(latest|current|today|now|2025|2026|election|vote|cm|chief minister|pm|prime minister|president|score|match|price|news|update|who is|kobe|ekhon|ajker|bortoman|khobor)\b",
        t
    ))

async def fetch_live_web_context(query: str) -> tuple[str, str]:
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    async with httpx.AsyncClient(timeout=12.0) as client:
        if tavily_key:
            try:
                r = await client.post(
                    "https://api.tavily.com/search",
                    json={"api_key": tavily_key, "query": query, "max_results": 5, "search_depth": "basic"},
                )
                if r.status_code == 200:
                    results = r.json().get("results", [])
                    lines = [f"- {it.get('title','')}: {it.get('content','')}" for it in results if it.get("content")]
                    if lines:
                        return "\n".join(lines[:5]), "tavily"
            except Exception:
                pass
        if serper_key:
            try:
                r = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": query, "num": 5},
                )
                if r.status_code == 200:
                    org = r.json().get("organic", [])
                    lines = [f"- {it.get('title','')}: {it.get('snippet','')}" for it in org if it.get("snippet")]
                    if lines:
                        return "\n".join(lines[:5]), "serper"
            except Exception:
                pass
        # Zero-key fallback 1: DuckDuckGo HTML search (real live web snippets, no API key needed)
        try:
            r = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            )
            if r.status_code == 200:
                snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, flags=re.S)
                titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', r.text, flags=re.S)
                parts = []
                for idx, sn in enumerate(snippets[:5]):
                    clean_sn = re.sub(r"<[^>]+>", " ", sn)
                    clean_sn = re.sub(r"\s+", " ", clean_sn).strip()
                    clean_ti = re.sub(r"<[^>]+>", " ", titles[idx]) if idx < len(titles) else ""
                    clean_ti = re.sub(r"\s+", " ", clean_ti).strip()
                    if clean_sn:
                        parts.append(f"- {clean_ti}: {clean_sn}" if clean_ti else f"- {clean_sn}")
                if parts:
                    return "\n".join(parts[:5]), "ddg-web"
        except Exception:
            pass
        # Zero-key fallback 2: DuckDuckGo Instant Answer API
        try:
            r = await client.get("https://api.duckduckgo.com/", params={"q": query, "format": "json", "no_html": 1})
            if r.status_code == 200:
                d = r.json()
                parts = []
                if d.get("AbstractText"):
                    parts.append(f"- {d.get('Heading','')}: {d.get('AbstractText')}")
                for rt in (d.get("RelatedTopics") or [])[:4]:
                    if isinstance(rt, dict) and rt.get("Text"):
                        parts.append(f"- {rt.get('Text')}")
                if parts:
                    return "\n".join(parts[:5]), "duckduckgo"
        except Exception:
            pass
    return "", "none"

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "examaura-ai-proxy",
        "tavily_configured": bool(os.getenv("TAVILY_API_KEY", "").strip()),
        "serper_configured": bool(os.getenv("SERPER_API_KEY", "").strip()),
    }

@app.post("/api/ai/ask")
async def ask_ai(req: AskReq):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")

    lang = detect_lang(req.prompt)
    lang_rule = {
        "bn": "Reply 100% in natural Bengali.",
        "hi": "Reply 100% in natural Hindi.",
        "en": "Reply 100% in clear English without mixing Bengali/Hindi.",
    }[lang]

    today_str = datetime.now().strftime("%A, %B %d, %Y")
    web_ctx, web_src = ("", "none")
    if needs_live_web(req.prompt):
        web_ctx, web_src = await fetch_live_web_context(req.prompt)

    web_block = f"\n\nLIVE WEB SEARCH RESULTS ({web_src}):\n{web_ctx}\nUse these live results first if they answer the question." if web_ctx else ""
    acc_rule = (
        f"CURRENT DATE: {today_str}. Never claim it is 2024. "
        "You are a universal AI assistant capable of answering any topic. Verify math step-by-step, "
        "use only verified facts without guessing, and prioritize live web results when provided."
    )
    sys_prompt = f"{req.system} {acc_rule} {lang_rule}{web_block}".strip()

    contents = []
    for m in (req.history or [])[-8:]:
        if isinstance(m, dict) and m.get("text"):
            role = "user" if m.get("role") == "user" else "model"
            contents.append({"role": role, "parts": [{"text": str(m["text"])[:2200]}]})
    if not contents or contents[-1]["role"] != "user" or contents[-1]["parts"][0]["text"] != req.prompt:
        contents.append({"role": "user", "parts": [{"text": req.prompt}]})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{req.model}:generateContent?key={api_key}"
    payload = {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "generationConfig": {"temperature": 0.1, "topP": 0.8, "maxOutputTokens": 2048},
        "tools": [{"google_search": {}}],
    }

    async with httpx.AsyncClient(timeout=28.0) as client:
        r = await client.post(url, json=payload)
        data = r.json()
        if r.status_code >= 400:
            payload.pop("tools", None)
            r = await client.post(url, json=payload)
            data = r.json()
            if r.status_code >= 400:
                raise HTTPException(status_code=r.status_code, detail=data)
        text = "".join(
            p.get("text", "")
            for c in data.get("candidates", [])
            for p in c.get("content", {}).get("parts", [])
        ).strip()
        return {
            "text": clean_output(text),
            "lang": lang,
            "web_used": bool(web_ctx),
            "source": web_src,
        }
