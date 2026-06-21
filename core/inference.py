"""
Advisory synthesis via text LLM (Ollama).

Takes the output of all analysis modules (classifier, weather, soil, crop history)
and asks the text LLM to produce a structured JSON advisory for the farmer.

Two responsibilities:
  1. _load_kb()  — read the crop knowledge base from crops/<crop>.json and format
                   it as plain text for the LLM prompt. Narrows to one disease entry
                   when the classifier already identified the condition, preventing
                   the LLM from mixing up spray recipes.
  2. run()       — assemble the full prompt, call Ollama, and parse the JSON response.
"""

import json
from pathlib import Path

import httpx

from config import OLLAMA_URL, TEXT_MODEL, TEXT_TIMEOUT
from modules.base import ModuleContext

_KB_DIR = Path(__file__).parent.parent / "crops"


def _load_kb(crop: str, condition: str = "") -> str:
    """
    Load crops/<crop>.json and return it formatted as a plain-text block for the LLM.
    If `condition` matches a known disease entry, only that entry is included —
    this prevents the LLM from mixing up treatments across different diseases.
    Returns an empty string if the file is missing or unreadable.
    """
    path = _KB_DIR / f"{crop}.json"
    if not path.exists():
        return ""
    try:
        kb       = json.loads(path.read_text())
        diseases = kb.get("diseases", {})
        lines    = [
            f"KNOWLEDGE BASE for {crop}",
            f"Region: {kb.get('primary_region','')}",
            f"Dominant variety: {kb.get('dominant_variety','unknown')}",
        ]

        # Narrow to a single disease when classifier already identified it.
        if condition and condition in diseases:
            entries = {condition: diseases[condition]}
        else:
            entries = diseases

        for disease, info in entries.items():
            lines.append(f"\n--- {disease} ---")
            if info.get("causal_agent"):
                lines.append(f"  Cause: {info['causal_agent']}")
            lines.append(f"  Symptoms: {info.get('visual_symptoms','')}")
            if info.get("favourable_conditions"):
                lines.append(f"  Triggered by: {info['favourable_conditions']}")
            if info.get("severity_note"):
                lines.append(f"  Severity: {info['severity_note']}")
            if info.get("immediate_actions"):
                lines.append(f"  Immediate actions: {'; '.join(info['immediate_actions'])}")
            if info.get("preventive_measures"):
                lines.append(f"  Prevention: {'; '.join(info['preventive_measures'])}")
            if info.get("do_not"):
                lines.append(f"  Do NOT: {'; '.join(info['do_not'])}")
            if info.get("watch_for"):
                lines.append(f"  Watch for: {'; '.join(info['watch_for'])}")
            if info.get("timeline"):
                lines.append(f"  Timeline: {info['timeline']}")
        return "\n".join(lines)
    except Exception:
        return ""


# Prompt template — {crop}, {context_block}, {kb_block} are substituted at call time.
# Rules in the prompt are invariant constraints the LLM must always respect:
#   - spray timing (rain/heat windows)
#   - soil moisture inference
#   - KB product priority (no invented dosages)
_PROMPT = """\
You are an expert agricultural advisor specialising in {crop} cultivation in Maharashtra, India (Solapur/Nashik belt).
A farmer has uploaded a photo of their {crop} crop.

Below is what each analysis module found:

{context_block}

{kb_block}

Rules you MUST follow when building the advisory:

SPRAY TIMING:
- If rain is forecast or humidity > 85%, delay contact sprays (copper, mancozeb) — they wash off within 4h of rain.
- Never recommend spraying between 11am–3pm in temperatures above 35°C — phytotoxicity risk.
- If it rained heavily in the last 24h (>15mm), recommend waiting 48h before spraying unless systemic fungicide.

SOIL & MOISTURE:
- Sandy soil (sand% > 60): drains fast, disease spreads slower via water but drought stress cracks fruit — increase irrigation frequency, reduce volume.
- Clay soil (clay% > 40): retains moisture, creates high-humidity at canopy — fungal diseases spread faster, ensure drainage channels are clear.
- Estimate soil moisture from recent rainfall + soil type. Flag if root rot risk is high (clay + heavy rain + standing water).
- If no soil data is available, skip soil_note.

ROOT CONDITION:
- Cannot be determined from a photo alone. If disease pattern suggests root involvement (wilting despite irrigation, yellowing from base up), add a root inspection step to immediate_actions.

KNOWLEDGE BASE PRIORITY:
- Use the exact product names, dosages, and intervals from the knowledge base above.
- Do not invent products or dosages not present in the knowledge base.
- If the KB has no entry for the detected condition, say so clearly and recommend consulting a local KVK (Krishi Vigyan Kendra).

If the classifier flagged the condition as UNCERTAIN, reflect that uncertainty — do not give a confident diagnosis.

Respond ONLY with valid JSON — no markdown, no explanation, just the JSON object:
{{
  "condition":         "disease or condition name, or 'Unrecognised' if uncertain",
  "severity":          "healthy | mild | moderate | severe | unknown",
  "confidence":        "high | medium | low",
  "immediate_actions": ["step 1 with exact product/dosage from KB", "step 2"],
  "spray_timing":      "specific advice on when to spray given current weather conditions",
  "do_not":            ["specific thing to avoid and why"],
  "watch_for":         ["specific symptom to monitor in next 7 days"],
  "weather_note":      "how current + historical temperature/humidity/rain affects this disease",
  "soil_note":         "soil type drainage implications and estimated moisture risk — omit if no soil data",
  "root_note":         "root condition signals to check physically — omit if not relevant",
  "timeline":          "realistic timeline for improvement or escalation"
}}"""


_TEXT_QUERY_PROMPT = """\
You are an expert agricultural advisor specialising in {crop} cultivation in Maharashtra, India (Solapur/Nashik belt).
The farmer is asking: {query}

Current field conditions:
{context_block}

{kb_block}

Rules you MUST follow:

SPRAY TIMING:
- If rain is forecast or humidity > 85%, delay contact sprays (copper, mancozeb) — they wash off within 4h of rain.
- Never recommend spraying between 11am–3pm in temperatures above 35°C — phytotoxicity risk.
- If it rained heavily in the last 24h (>15mm), recommend waiting 48h before spraying unless systemic fungicide.

SOIL & MOISTURE:
- Sandy soil (sand% > 60): drains fast — increase irrigation frequency, reduce volume.
- Clay soil (clay% > 40): high canopy humidity — fungal disease spreads faster, ensure drainage.
- If no soil data is available, skip soil advice.

KNOWLEDGE BASE PRIORITY:
- Use exact product names, dosages, and intervals from the knowledge base above.
- Do not invent products or dosages not present in the knowledge base.
- If the KB has no entry for the question, say so and recommend consulting a local KVK.

Answer the farmer's question clearly and practically. Be direct and specific — no preamble.
Reply in plain text (no markdown, no JSON)."""


async def run_text_query(query: str, crop: str, contexts: list[ModuleContext]) -> str:
    """
    Answer a free-form farming question using weather + soil context and the crop KB.
    Returns a plain-text advisory string (not a JSON advisory like run()).
    """
    context_block = "\n".join(
        f"[{c.module_name.upper()}] {c.summary}"
        for c in contexts
        if c.available
    ) or "No field conditions available."

    kb_block = _load_kb(crop) if crop else ""

    payload = {
        "model":  TEXT_MODEL,
        "prompt": _TEXT_QUERY_PROMPT.format(
            crop=crop or "the crop",
            query=query,
            context_block=context_block,
            kb_block=kb_block,
        ),
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=TEXT_TIMEOUT) as client:
        r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
        r.raise_for_status()
        return r.json()["response"].strip()


async def run(crop: str, contexts: list[ModuleContext]) -> dict:
    """
    Assemble module outputs into a prompt and call the text LLM (Ollama) to produce
    a structured JSON advisory.

    Steps:
      1. Build context_block from all available module summaries.
      2. Load the KB narrowed to the classifier's detected disease (if any).
      3. POST to Ollama /api/generate with the combined prompt.
      4. Extract and parse the JSON object from the raw response.

    Returns a dict matching the _PROMPT JSON schema, or {"error": ..., "raw": ...} on failure.
    """
    context_block = "\n".join(
        f"[{c.module_name.upper()}] {c.summary}"
        for c in contexts
        if c.available
    )
    if not context_block:
        context_block = "No context modules available."

    # Narrow KB to the classifier's detected condition so the LLM doesn't mix spray recipes.
    detected = ""
    for c in contexts:
        if c.module_name == "classifier" and c.available:
            detected = c.detail.get("condition", "")
            break

    kb_block = _load_kb(crop, condition=detected)

    payload = {
        "model":  TEXT_MODEL,
        "prompt": _PROMPT.format(crop=crop, context_block=context_block, kb_block=kb_block),
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=TEXT_TIMEOUT) as client:
        r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
        r.raise_for_status()
        raw = r.json()["response"].strip()

    # Extract the JSON object — the model sometimes wraps it in explanation text.
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1 or end == 0:
        return {"error": "Model did not return valid JSON", "raw": raw}

    try:
        return json.loads(raw[start:end])
    except json.JSONDecodeError as e:
        return {"error": f"JSON parse failed: {e}", "raw": raw}
