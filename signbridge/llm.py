"""GenAI layer. Two uses, both *constrained* so the model cannot invent content:

  1. rerank_candidates(): pick one word from the decoder's n-best list (or keep the raw spelling) using sentence
     context. The model returns an index; anything outside the list is rejected -> it cannot hallucinate a word.
  2. coach text (see coach.py): free-text tips that are machine-verified against measured finger geometry.

Gemini model names change quickly (Google's deprecation page lists gemini-2.5-flash as legacy with restricted
access and recommends gemini-3.5-flash-lite / gemini-3.8-flash for new projects as of Dec 2026), so the model is
configurable: SIGNBRIDGE_GEMINI_MODELS="modelA,modelB" (tried in order).
"""
from __future__ import annotations
import json, os, re, time
from typing import Callable, Optional

DEFAULT_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]


class GeminiClient:
    """Thin wrapper over google-genai with model fallback. generate_json() returns a dict or None."""
    def __init__(self, api_key: Optional[str] = None, models: Optional[list] = None, timeout_s: float = 8.0):
        try:
            from dotenv import load_dotenv; load_dotenv()
        except Exception:
            pass
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        env_models = os.getenv("SIGNBRIDGE_GEMINI_MODELS")
        self.models = models or ([m.strip() for m in env_models.split(",")] if env_models else DEFAULT_MODELS)
        self.timeout_s, self._client, self.last_model, self.last_latency = timeout_s, None, None, None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_text(self, prompt: str, temperature: float = 0.0, max_tokens: int = 300, json_mode: bool = False):
        if not self.available:
            return None
        from google.genai import types
        cfg = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens,
                                          response_mime_type="application/json" if json_mode else "text/plain")
        for m in self.models:
            try:
                t = time.perf_counter()
                r = self._get().models.generate_content(model=m, contents=prompt, config=cfg)
                self.last_model, self.last_latency = m, time.perf_counter() - t
                if r.text:
                    return r.text
            except Exception:           # model retired / quota / network -> try next, finally fall back offline
                continue
        return None

    def generate_json(self, prompt: str, **kw):
        txt = self.generate_text(prompt, json_mode=True, **kw)
        return parse_json(txt)


def parse_json(txt):
    if not txt:
        return None
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try: return json.loads(m.group(0))
            except Exception: return None
    return None


class CallableClient:
    """Wrap any f(prompt)->str|dict for tests / alternative back-ends (local LLM, mock)."""
    available = True
    def __init__(self, fn: Callable[[str], object]): self.fn = fn
    def generate_text(self, prompt, **kw):
        out = self.fn(prompt); return out if isinstance(out, str) or out is None else json.dumps(out)
    def generate_json(self, prompt, **kw):
        out = self.fn(prompt); return out if isinstance(out, dict) or out is None else parse_json(out)


# ---------------------------------------------------------------------------------------------- reranking
RERANK_PROMPT = """You are the spelling-repair step of an Indian Sign Language fingerspelling transcriber.
A noisy hand-shape classifier produced the letters below. Choose which candidate the signer most likely spelled.

Context (words already spelled in this session): {context}
Expected content type: {domain}
Raw letters from the classifier: {raw}
Candidates (index: word, lower score = better visual match):
{cands}

Rules: answer ONLY with JSON {{"choice": <index>}}. Use -1 to keep the raw letters unchanged. Never output a word that is not
in the candidate list. Prefer the visually best candidate unless context makes another one clearly more plausible."""


def rerank_candidates(cands, client, context=(), domain="names of people, places, or technical terms", margin_gate=None):
    """cands: list[decoder.Candidate]. Returns (chosen_word, info). Falls back to top-1 offline / on any violation."""
    info = {"llm_called": False, "rejected": False, "model": None}
    if not cands:
        return "", info
    top = cands[0].word
    if client is None or not getattr(client, "available", False) or len(cands) < 2:
        return top, info
    if margin_gate is not None and (cands[1].cost - cands[0].cost) > margin_gate:
        return top, info                                     # decoder is confident -> skip the LLM (saves ~1 s)
    raw = next((c.word for c in cands if not c.in_lexicon), cands[0].word)
    lines = "\n".join(f"{i}: {c.word}  (score {c.cost:.1f})" for i, c in enumerate(cands))
    res = client.generate_json(RERANK_PROMPT.format(context=" ".join(context) or "(none)", domain=domain, raw=raw, cands=lines),
                               max_tokens=40)
    info["llm_called"], info["model"] = True, getattr(client, "last_model", None)
    ch = res.get("choice") if isinstance(res, dict) else None
    if isinstance(ch, bool) or not isinstance(ch, int) or not (-1 <= ch < len(cands)):
        info["rejected"] = True
        return top, info
    return (raw if ch == -1 else cands[ch].word), info
