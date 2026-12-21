"""
llm.py
====================================================================
Optional LLM assist, over free-tier providers.

WHAT THE MODEL IS AND IS NOT FOR

It does not measure anything. Every dimension in the output comes from
the geometry engine; asking a language model for a wall thickness or a
bolt-circle radius would replace a measurement with a guess. Its job is
the reasoning step: given measured facts plus worked examples of
similar parts, propose HOW to decompose this one - which strategy,
which feature groups, in what order.

Its proposal is then applied by deterministic code and SCORED. If the
score does not improve, the proposal is discarded. That is what keeps a
confident wrong answer from reaching the output.

Providers, all with genuine free tiers. Set whichever you have:

    CADGEN_GEMINI_KEY      Google AI Studio  (gemini-2.0-flash)
    CADGEN_GROQ_KEY        Groq              (llama-3.3-70b-versatile)
    CADGEN_OPENROUTER_KEY  OpenRouter        (:free models)

in the environment or in cadgen/.env. With no key set, everything still
works - retrieval alone supplies the recipe.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from . import db


#: Model per provider. Each can be overridden with an env var, because
#: the hosted catalogue moves faster than this file does - the account
#: this was built against already served gemini-3.7-flash, several
#: generations past anything hardcodable at the time.
#: Free-tier capacity is shared and the newest models are the busiest -
#: gemini-3.7-flash, 3.1-pro and 2.5-flash all answered 503 "high
#: demand" within seconds of each other while 3.5-flash served happily.
#: A single hardcoded model therefore means intermittent silent loss of
#: the assist path, so each provider carries an ordered fallback list.
#: Default chosen by measurement, not by version number. Over three
#: hard parts, asking each model to pick the strategy that a full
#: geometric scoring says is correct:
#:
#:   gemini-3.6-flash        3/3 answered   3/3 correct   7.0s
#:   gemini-3.1-flash-lite   3/3 answered   3/3 correct   2.3s
#:   gemini-3.5-flash        3/3 answered   2/3 correct   6.0s
#:   gemini-3.7-flash        1/3 answered   1/1 correct   2.6s
#:   gemini-2.5-flash        0/3 answered   (503 high demand)
#:   gemini-3.1-pro-preview  0/3 answered   (503 high demand)
#:
#: The NEWEST model is the least usable here: free-tier capacity for it
#: is contended, and a plan that never arrives is worth nothing. 3.6
#: leads on accuracy and always answered; flash-lite matched it three
#: times faster and backs it up.
PROVIDERS = [
    {"name": "hermes", "env": "CADGEN_HERMES_KEY",
     "model": "nousresearch/hermes-3-llama-3.1-70b", "model_env": "CADGEN_HERMES_MODEL",
     "url_env": "CADGEN_HERMES_URL",
     "fallbacks": ["nousresearch/hermes-3-llama-3.1-405b:free", "nousresearch/hermes-3-llama-3.1-8b", "hermes-3"]},
    {"name": "gemini", "env": "CADGEN_GEMINI_KEY",
     "model": "gemini-3.5-flash", "model_env": "CADGEN_GEMINI_MODEL",
     "fallbacks": ["gemini-3.1-flash-lite", "gemini-3.6-flash",
                   "gemini-flash-latest", "gemini-3.7-flash"]},
    {"name": "groq", "env": "CADGEN_GROQ_KEY",
     "model": "llama-3.3-70b-versatile", "model_env": "CADGEN_GROQ_MODEL"},
    {"name": "openrouter", "env": "CADGEN_OPENROUTER_KEY",
     "model": "meta-llama/llama-3.3-70b-instruct:free",
     "model_env": "CADGEN_OPENROUTER_MODEL"},
]


def model_for(p: dict) -> str:
    return _key(p.get("model_env", "")) or p["model"]


def _key(env_name: str) -> str | None:
    v = os.environ.get(env_name)
    if v:
        return v
    # same .env the database credential uses
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, ".env"),
                 os.path.join(os.path.dirname(here), ".env")):
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith("#") or "=" not in line:
                        continue
                    k, val = line.split("=", 1)
                    if k.strip() == env_name:
                        return val.strip().strip('"').strip("'") or None
        except OSError:
            continue
    return None


def available() -> dict:
    """Which providers are configured, without revealing any key."""
    out = {}
    for p in PROVIDERS:
        out[p["name"]] = {"configured": bool(_key(p["env"]) or (p["name"] == "hermes" and _key(p.get("url_env", "")))),
                          "model": p["model"], "env": p["env"]}
    return out


def active() -> dict | None:
    for p in PROVIDERS:
        if _key(p["env"]) or (p["name"] == "hermes" and _key(p.get("url_env", ""))):
            return p
    return None


# --------------------------------------------------------------------
# transport
# --------------------------------------------------------------------

def _post(url, payload, headers, timeout=45):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


#: worth trying the next model for; anything else is our problem
RETRY_CODES = {429, 500, 502, 503, 504}


def _call_one(p, model, key, prompt, timeout, json_mode=True):
    """json_mode=False when asking for SOURCE CODE.

    Requesting application/json makes the model wrap the answer in a
    JSON envelope, so a request for VBA comes back as
    {"vba_code": "Option Explicit\\n..."} - valid JSON, useless as a
    macro, and it slips past any check that only looks for substrings.
    """
    if p["name"] == "hermes":
        url = _key(p.get("url_env", "")) or "https://openrouter.ai/api/v1/chat/completions"
        headers = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        data = _post(url, body, headers, timeout)
        return data["choices"][0]["message"]["content"]

    if p["name"] == "gemini":
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{model}:generateContent?key={key}")
        cfg = {"temperature": 0.2}
        if json_mode:
            cfg["responseMimeType"] = "application/json"
        data = _post(url, {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": cfg,
        }, {}, timeout)
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if p["name"] == "groq":
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        data = _post("https://api.groq.com/openai/v1/chat/completions", body,
                     {"Authorization": f"Bearer {key}"}, timeout)
        return data["choices"][0]["message"]["content"]

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = _post("https://openrouter.ai/api/v1/chat/completions", body, {"Authorization": f"Bearer {key}"}, timeout)
    return data["choices"][0]["message"]["content"]


def call_provider(provider_name: str | None, prompt: str, timeout=45, json_mode=True) -> tuple[str | None, str]:
    """Call a specific provider by name, falling back to any active provider."""
    target_p = None
    if provider_name:
        for p in PROVIDERS:
            if p["name"] == provider_name.lower():
                target_p = p
                break
    if target_p is None:
        target_p = active()
    if target_p is None:
        return None, "no provider configured"

    key = _key(target_p["env"])
    chain = [model_for(target_p)] + [m for m in target_p.get("fallbacks", []) if m != model_for(target_p)]
    last = ""
    for model in chain:
        try:
            return _call_one(target_p, model, key, prompt, timeout, json_mode), f"{target_p['name']}:{model}"
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:160]
            last = f"{target_p['name']}:{model} HTTP {e.code}: {body}"
            if e.code not in RETRY_CODES:
                return None, last
        except Exception as e:
            last = f"{target_p['name']}:{model} {type(e).__name__}: {e}"
    return None, last


def _call(prompt: str, timeout=45, json_mode=True) -> tuple[str | None, str]:
    """Try the preferred model, then its fallbacks on transient errors."""
    p = active()
    if p is None:
        return None, "no provider configured"
    key = _key(p["env"])

    chain = [model_for(p)] + [m for m in p.get("fallbacks", [])
                              if m != model_for(p)]
    last = ""
    for model in chain:
        try:
            return _call_one(p, model, key, prompt, timeout, json_mode), \
                f"{p['name']}:{model}"
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:160]
            last = f"{p['name']}:{model} HTTP {e.code}: {body}"
            if e.code not in RETRY_CODES:
                return None, last          # our fault; another model won't fix it
        except Exception as e:
            last = f"{p['name']}:{model} {type(e).__name__}: {e}"
    return None, last


# --------------------------------------------------------------------
# the one question we ask
# --------------------------------------------------------------------

PROMPT = """You are assisting a CAD reverse-engineering pipeline.

A geometry engine has ALREADY measured this part. Do not invent or
adjust any dimension - measurements are authoritative.

Your task is to choose a reconstruction PLAN.

MEASURED FACTS FOR THE NEW PART
{facts}

WHAT THE GEOMETRY ENGINE PRODUCED ON ITS OWN
strategy: {strategy}
score (IoU vs the scan): {iou}
feature groups: {groups}

SIMILAR PARTS ALREADY SOLVED WELL (nearest neighbours from the corpus)
{examples}

CONSENSUS OF THOSE NEIGHBOURS
{recipe}

Reply with ONLY a JSON object:
{{
  "strategy": "plate" | "stack",
  "expected_groups": ["..."],
  "concerns": ["short notes on what looks wrong or risky"],
  "reasoning": "two sentences at most"
}}

"plate" means a slab with cuts, pockets and pattern rings - readable and
parametric, only honest when the part really is slab-like.
"stack" means extruded outlines merged along the axis - works on
anything, less parametric.
Prefer "plate" when the neighbours agree it fits; a low engine score
with neighbours on "stack" is a strong signal to use "stack".
"""


def plan(tree_dict: dict, metrics: dict, neighbours: list, recipe_d: dict,
         timeout=45) -> dict:
    """Ask for a reconstruction plan. Never raises."""
    m = tree_dict.get("measurements", {}) or {}
    facts = {
        "bbox_mm": m.get("bbox_mm"),
        "base_axis": m.get("base_axis"),
        "faces": m.get("faces"),
        "watertight": m.get("watertight"),
        "engineering": m.get("engineering", {}),
    }
    groups = [(g["name"], g["op"], len(g["features"]))
              for g in tree_dict.get("groups", [])]
    examples = [{
        "part": n["part_id"], "iou": n["iou"], "strategy": n["strategy"],
        "bbox_mm": n.get("bbox_mm"),
        "groups": [g[0] for g in n.get("groups", [])],
    } for n in neighbours[:5]]

    prompt = PROMPT.format(
        facts=json.dumps(facts, indent=2)[:2000],
        strategy=m.get("strategy"), iou=metrics.get("iou"),
        groups=json.dumps(groups)[:800],
        examples=json.dumps(examples, indent=2)[:2500],
        recipe=json.dumps(recipe_d, indent=2)[:800])

    text, who = _call(prompt, timeout)
    if text is None:
        return {"ok": False, "provider": who, "plan": None}

    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        raw = raw[4:] if raw.lower().startswith("json") else raw
    try:
        parsed = json.loads(raw)
    except Exception:
        start, end = raw.find("{"), raw.rfind("}")
        try:
            parsed = json.loads(raw[start:end + 1])
        except Exception:
            return {"ok": False, "provider": who,
                    "plan": None, "raw": text[:400]}

    return {"ok": True, "provider": who, "plan": parsed}
