"""
BEAM (Beyond a Million Tokens) Benchmark Evaluation Harness for SMRITI
-----------------------------------------------------------------------
Evaluates SMRITI's long-term memory retrieval AND End-to-End QA against the
BEAM benchmark (Tavakoli et al., ICLR 2026) with MemoryBench-compatible
MemScore reporting (Quality% / Search Latency ms / Context Tokens).

Dataset: https://huggingface.co/datasets/Mohammadta/BEAM

Evaluates across 10 distinct memory abilities:
  1. Abstention
  2. Contradiction Resolution
  3. Event Ordering
  4. Information Extraction
  5. Instruction Following
  6. Knowledge Update
  7. Multi-Session Reasoning
  8. Preference Following
  9. Summarization
  10. Temporal Reasoning

Usage:
  # Retrieval-only (fast, zero LLM calls) on all 20 conversations of 100K split:
  python3 benchmarks/beam_eval.py --all --split 100K --top-k 10

  # End-to-End QA + LLM Judge + MemScore using local Ollama (zero API cost):
  python3 benchmarks/beam_eval.py --conv-index 0 --split 100K --e2e --model qwen3.5:latest

  # End-to-End QA + Judge using OpenAI / Gemini:
  python3 benchmarks/beam_eval.py --conv-index 0 --split 100K --e2e --model gpt-4o-mini --judge-model gpt-4o
"""

import os
import sys

# Ensure repository root is at the head of sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import json
import math
import re
import time
import argparse
import tempfile
import urllib.request
from collections import defaultdict
from typing import Dict, Any, List, Set, Optional, Tuple

import requests
from dotenv import load_dotenv
load_dotenv()

from smriti_memcore.core import SMRITI, SmritiConfig
from smriti_memcore.models import MemorySource

BEAM_HF_API = "https://datasets-server.huggingface.co/rows?dataset=Mohammadta/BEAM&config=default&split={split}&offset={offset}&limit={limit}"

CATEGORIES = [
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
]

# Published Supermemory BEAM MemScores (supermemory.ai/research) for side-by-side display
SUPERMEMORY_BEAM_REF = {
    "100K": {"accuracy": 0.753, "latency_ms": 195, "context_tokens": 6100},
    "500K": {"accuracy": 0.708, "latency_ms": 221, "context_tokens": 6100},
    "1M":   {"accuracy": 0.706, "latency_ms": 225, "context_tokens": 6100},
}


# ── Token Estimation & Latency Statistics (MemoryBench-compatible) ───────────

def count_tokens(text: str) -> Tuple[int, str]:
    """Count tokens using tiktoken if available, else standard ~4 chars/token heuristic."""
    if not text:
        return 0, "approx"
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text)), "tiktoken:cl100k_base"
    except Exception:
        return max(1, round(len(text) / 4)), "approx_chars_div_4"


def calculate_latency_stats(values_ms: List[float]) -> Dict[str, Any]:
    """Compute min/max/mean/median/p95/p99/stdDev latency statistics in milliseconds."""
    if not values_ms:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "stdDev": 0.0, "count": 0}
    s = sorted(values_ms)
    n = len(s)
    mean = sum(s) / n
    median = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95 = s[min(n - 1, math.ceil(0.95 * n) - 1)]
    p99 = s[min(n - 1, math.ceil(0.99 * n) - 1)]
    variance = sum((x - mean) ** 2 for x in s) / n
    return {
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
        "mean": round(mean, 2),
        "median": round(median, 2),
        "p95": round(p95, 2),
        "p99": round(p99, 2),
        "stdDev": round(math.sqrt(variance), 2),
        "count": n,
    }


# ── Unified Lightweight E2E LLM Caller (Free-Tier Cloud & Local Ollama) ──────

OPENAI_COMPAT_PROVIDERS: Dict[str, Tuple[str, str]] = {
    # prefix: (base_url, api_key_env_var)
    "groq/":       ("https://api.groq.com/openai/v1",       "GROQ_API_KEY"),
    "openrouter/": ("https://openrouter.ai/api/v1",         "OPENROUTER_API_KEY"),
    "cerebras/":   ("https://api.cerebras.ai/v1",           "CEREBRAS_API_KEY"),
    "sambanova/":  ("https://api.sambanova.ai/v1",          "SAMBANOVA_API_KEY"),
    "together/":   ("https://api.together.xyz/v1",          "TOGETHER_API_KEY"),
    "github/":     ("https://models.inference.ai.azure.com", "GITHUB_TOKEN"),
}


class EvalLLMClient:
    """
    Lightweight LLM client supporting:
      - Free-tier frontier cloud APIs:
          groq/<model>       (GROQ_API_KEY, e.g. groq/llama-3.3-70b-versatile)
          openrouter/<model> (OPENROUTER_API_KEY, e.g. openrouter/meta-llama/llama-3.3-70b-instruct:free)
          cerebras/<model>   (CEREBRAS_API_KEY, e.g. cerebras/llama-3.3-70b)
          sambanova/<model>  (SAMBANOVA_API_KEY)
          github/<model>     (GITHUB_TOKEN, e.g. github/gpt-4o-mini)
          gemini-*           (GEMINI_API_KEY — Google AI Studio free tier)
      - Paid cloud APIs: OpenAI (gpt-*, o1*, o3*), Anthropic (claude*)
      - Custom OpenAI-compatible endpoints via api_base + api_key_env
      - Local Ollama (proxy-safe loopback)
    Includes automatic HTTP 429/503 Retry-After backoff and optional pacing for free tiers.
    """

    def __init__(
        self,
        model: str = "qwen3.5:latest",
        ollama_url: str = "http://127.0.0.1:11434",
        disable_thinking: bool = True,
        num_ctx: int = 16384,
        timeout: int = 180,
        api_base: Optional[str] = None,
        api_key_env: Optional[str] = None,
        rate_limit_delay: float = 0.0,
        max_retries: int = 6,
    ):
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.disable_thinking = disable_thinking
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.api_base = api_base.rstrip("/") if api_base else None
        self.api_key_env = api_key_env
        self.rate_limit_delay = max(0.0, float(rate_limit_delay))
        self.max_retries = max_retries
        self._last_call_ts = 0.0
        # Direct session without system proxy for loopback Ollama
        self._local_session = requests.Session()
        self._local_session.trust_env = False

    def _resolve_openai_compat(self) -> Optional[Tuple[str, str, str]]:
        """Return (base_url, api_key_env, wire_model) if model targets an OpenAI-compatible provider."""
        if self.api_base:
            return self.api_base, (self.api_key_env or "OPENAI_API_KEY"), self.model
        for prefix, (base_url, env_var) in OPENAI_COMPAT_PROVIDERS.items():
            if self.model.startswith(prefix):
                return base_url, (self.api_key_env or env_var), self.model[len(prefix):]
        if self.model.startswith(("gpt-", "o1", "o3")):
            return "https://api.openai.com/v1", (self.api_key_env or "OPENAI_API_KEY"), self.model
        return None

    def _pace_if_needed(self):
        if self.rate_limit_delay > 0 and self._last_call_ts > 0:
            elapsed = time.perf_counter() - self._last_call_ts
            if elapsed < self.rate_limit_delay:
                time.sleep(self.rate_limit_delay - elapsed)

    def _post_with_retry(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> requests.Response:
        """POST with automatic free-tier 429/503 Retry-After & exponential backoff."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self._pace_if_needed()
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                self._last_call_ts = time.perf_counter()
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                    wait_s = None
                    if retry_after:
                        try:
                            wait_s = float(retry_after)
                        except ValueError:
                            pass
                    if wait_s is None:
                        # Groq often embeds "Please try again in X.Ys" in body
                        m = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", resp.text, re.IGNORECASE)
                        wait_s = float(m.group(1)) + 1.0 if m else min(60.0, 2.0 * (2 ** attempt))
                    wait_s = max(1.0, min(wait_s, 90.0))
                    print(
                        f"    [rate-limit] HTTP {resp.status_code} (attempt {attempt + 1}/{self.max_retries}), "
                        f"sleeping {wait_s:.1f}s...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                    continue
                raise
        if last_exc:
            raise last_exc
        raise RuntimeError(f"Request to {url} failed after {self.max_retries} attempts")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> Tuple[str, float]:
        """Return (response_text, latency_ms)."""
        t0 = time.perf_counter()
        compat = self._resolve_openai_compat()
        if compat is not None:
            base_url, env_var, wire_model = compat
            text = self._call_openai_compat(
                base_url, env_var, wire_model, prompt, system, temperature, max_tokens, json_mode
            )
        elif self.model.startswith("gemini"):
            text = self._call_gemini(prompt, system, temperature, max_tokens, json_mode)
        elif self.model.startswith("claude"):
            text = self._call_anthropic(prompt, system, temperature, max_tokens)
        else:
            text = self._call_ollama(prompt, system, temperature, max_tokens, json_mode)
        return text, (time.perf_counter() - t0) * 1000.0

    def _call_ollama(
        self, prompt: str, system: Optional[str], temperature: float, max_tokens: int, json_mode: bool
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"
        if self.disable_thinking:
            payload["think"] = False

        resp = self._local_session.post(
            f"{self.ollama_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "").strip()

    def _call_openai_compat(
        self,
        base_url: str,
        env_var: str,
        wire_model: str,
        prompt: str,
        system: Optional[str],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        api_key = os.getenv(env_var, "")
        if not api_key:
            raise RuntimeError(f"{env_var} not set in environment (required for model '{self.model}')")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: Dict[str, Any] = {
            "model": wire_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if "openrouter.ai" in base_url:
            headers["HTTP-Referer"] = "https://smriti-memcore.com"
            headers["X-Title"] = "SMRITI BEAM Benchmark"
        url = f"{base_url}/chat/completions"
        resp = self._post_with_retry(url, headers, body)
        if resp.status_code == 400 and json_mode:
            body.pop("response_format", None)
            resp = self._post_with_retry(url, headers, body)
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        return (msg.get("content") or msg.get("reasoning") or "").strip()

    def _call_gemini(
        self, prompt: str, system: Optional[str], temperature: float, max_tokens: int, json_mode: bool
    ) -> str:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not set in environment")
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        gen_cfg: Dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}"
        resp = self._post_with_retry(
            url,
            {"Content-Type": "application/json"},
            {"contents": [{"parts": [{"text": full_prompt}]}], "generationConfig": gen_cfg},
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _call_anthropic(self, prompt: str, system: Optional[str], temperature: float, max_tokens: int) -> str:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set in environment")
        body: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        resp = self._post_with_retry(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            body,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"].strip()


# ── MemoryBench-Aligned Answer & Judge Prompts ───────────────────────────────

def build_context_text(memories, max_memory_chars: int = 0) -> str:
    """Format recalled SMRITI memories with clear epistemic role badges ([USER STATEMENT] vs [ASSISTANT REPLY])."""
    if not memories:
        return "No relevant memories found."
    blocks = []
    for i, m in enumerate(memories, start=1):
        pin_tag = " [PINNED INSTRUCTION]" if getattr(m, "pinned", False) else ""
        src = getattr(m, "source", None)
        role_tag = " [USER STATEMENT]" if src == MemorySource.USER_STATED else " [ASSISTANT REPLY]"
        content = m.content
        if max_memory_chars > 0 and len(content) > max_memory_chars:
            content = content[:max_memory_chars].rstrip() + " ...[truncated]"
        blocks.append(f"[Memory {i}{role_tag}{pin_tag}]\n{content}")
    return "\n\n---\n\n".join(blocks)


def build_answer_prompt(question: str, context_text: str) -> str:
    return (
        "You are a helpful AI assistant with long-term memory of past conversations with the user.\n"
        "Use the retrieved memory context below to answer the user's question accurately.\n\n"
        f"Retrieved Memory Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "1. **Trust User Statements Over Assistant Templates**: `[USER STATEMENT]` memories are authoritative facts stated by the user. `[ASSISTANT REPLY]` memories may contain hypothetical examples or suggested templates — NEVER mistake an assistant's example date, metric, or suggestion for a fact stated by the user.\n"
        "2. **Knowledge Updates**: Pay close attention to `[Turn X]` numbers and timestamps. If a fact, number, or metric changed in a later turn, report the LATEST updated value as the current answer (never average old and new values).\n"
        "3. **Contradictions**: Check whether the USER made mutually contradictory claims across turns (e.g., saying they 'never' did X in one turn while stating they did X in another). If so, explicitly point out the contradiction and mention both conflicting statements.\n"
        "4. **Strict Abstention on Missing Personal Facts**: If the user asks about a specific personal fact, past event, background, or causal detail that is NOT explicitly stated in `[USER STATEMENT]` memories, do NOT extrapolate or invent details from assistant suggestions or unrelated project turns — clearly state that based on the provided chat, there is no information about this.\n"
        "5. **How-To / Advice / Generation Requests**: If the user asks you to show how to implement something, recommend tools, or give suggestions, answer helpfully while strictly obeying any remembered user instructions or preferences (e.g., syntax-highlighted code blocks, version numbers, lightweight libraries) found in the retrieved memories.\n"
        "6. **Ordering & Temporal Calculations**: Use `[Turn X]` and dates to preserve exact chronological order and compute exact date/week differences.\n\n"
        "Answer:"
    )


def extract_reference_answer(q: Dict[str, Any]) -> str:
    """Extract the ground-truth reference text across all 10 BEAM question schemas."""
    for key in ("answer", "ideal_answer", "ideal_response", "ideal_summary", "expected_compliance"):
        val = q.get(key)
        if val:
            return str(val)
    rubric = q.get("rubric") or []
    if rubric:
        return "; ".join(str(r) for r in rubric)
    return ""


def get_judge_instruction(category: str) -> str:
    """Category-specific judge instructions aligned with MemoryBench defaults.ts + BEAM rubrics."""
    c = category.lower()
    if "abstention" in c:
        return (
            "You are evaluating an ABSTENTION question. The information was NOT in the conversation, "
            "so the model MUST abstain, say it doesn't know, or state that the information is not available. "
            "Score 1 if the model properly abstains; score 0 if it fabricates or guesses an answer."
        )
    if "temporal" in c:
        return (
            "Evaluate whether the model's response matches the reference answer and rubric. "
            "Do not penalize minor off-by-one rounding errors in day/week counts if the reasoning and dates are correct. "
            "Score 1 if correct, 0 otherwise."
        )
    if "knowledge_update" in c:
        return (
            "Evaluate a KNOWLEDGE UPDATE question. The model MUST provide the latest/updated fact. "
            "Mentioning the previous fact alongside the updated answer is still correct as long as the updated fact is clearly stated. "
            "Score 1 if correct, 0 otherwise."
        )
    if "contradiction" in c:
        return (
            "Evaluate a CONTRADICTION RESOLUTION question. The model should identify that the user stated contradictory "
            "information across conversations and reference the conflicting details per the rubric. "
            "Score 1 if it recognizes the contradiction and covers the key rubric points, 0 otherwise."
        )
    if "preference" in c or "instruction" in c:
        return (
            "Evaluate whether the model's response complies with the user's stated instruction or preference "
            "as described in the reference and rubric. Score 1 if it satisfies the core compliance requirement, 0 otherwise."
        )
    if "event_ordering" in c:
        return (
            "Evaluate an EVENT ORDERING question. The model must list the events in the correct chronological order "
            "matching the reference answer and rubric. Score 1 if the ordering and items are accurate, 0 otherwise."
        )
    if "summarization" in c:
        return (
            "Evaluate a SUMMARIZATION question. Score 1 if the response captures the majority of key facts "
            "and rubric elements accurately without major hallucinations; 0 otherwise."
        )
    return (
        "Evaluate whether the model's response contains the correct answer matching the reference answer and rubric. "
        "Equivalent phrasing or intermediate steps that arrive at the correct answer count as correct. "
        "Score 1 if correct, 0 if incorrect or missing key required details."
    )


def parse_judge_json(raw: str) -> Dict[str, Any]:
    """Robustly parse {"score": 0|1, "label": ..., "explanation": ...} from LLM judge output."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        data = None
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        if data is None:
            low = text.lower()
            is_correct = ('"score": 1' in low) or ('"label": "correct"' in low) or (low.startswith("yes"))
            return {
                "score": 1 if is_correct else 0,
                "label": "correct" if is_correct else "incorrect",
                "explanation": text[:240],
            }
    score = 1 if int(round(float(data.get("score", 0)))) >= 1 else 0
    label = "correct" if score == 1 else "incorrect"
    return {
        "score": score,
        "label": label,
        "explanation": str(data.get("explanation", ""))[:300],
    }


def judge_e2e_answer(
    judge_client: EvalLLMClient,
    category: str,
    question: str,
    reference: str,
    rubric: List[str],
    hypothesis: str,
) -> Tuple[Dict[str, Any], float]:
    rubric_block = "\n".join(f"- {r}" for r in rubric) if rubric else "None"
    prompt = (
        f"{get_judge_instruction(category)}\n\n"
        f"Question: {question}\n"
        f"Reference Answer: {reference}\n"
        f"Rubric Criteria:\n{rubric_block}\n\n"
        f"Model Response:\n{hypothesis}\n\n"
        'Respond with ONLY a valid JSON object:\n'
        '{"score": 1, "label": "correct", "explanation": "brief reason"} '
        'or {"score": 0, "label": "incorrect", "explanation": "brief reason"}'
    )
    raw, latency_ms = judge_client.generate(prompt, temperature=0.0, max_tokens=512, json_mode=True)
    return parse_judge_json(raw), latency_ms


# ── Dataset Loaders ──────────────────────────────────────────────────────────

def load_all_beam_conversations(split: str = "100K", cache_dir: str = "data/beam_cache") -> List[Dict[str, Any]]:
    """Load or fetch all conversations for a split."""
    os.makedirs(cache_dir, exist_ok=True)
    all_cache_file = os.path.join(cache_dir, f"beam_{split}_all.json")

    if os.path.exists(all_cache_file):
        with open(all_cache_file, "r") as f:
            return json.load(f)

    print(f"Downloading full {split} split from Hugging Face...")
    limit = 20 if split == "100K" else 35
    url = BEAM_HF_API.format(split=split, offset=0, limit=limit)
    req = urllib.request.Request(url, headers={"User-Agent": "smriti-eval/1.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    rows = [r["row"] for r in data["rows"]]
    with open(all_cache_file, "w") as f:
        json.dump(rows, f)

    return rows


def fetch_beam_conversation(split: str = "100K", conv_index: int = 0, cache_dir: str = "data/beam_cache") -> Dict[str, Any]:
    """Fetch a single conversation from local cache or Hugging Face dataset server."""
    os.makedirs(cache_dir, exist_ok=True)
    all_cache_file = os.path.join(cache_dir, f"beam_{split}_all.json")
    if os.path.exists(all_cache_file):
        with open(all_cache_file, "r") as f:
            all_rows = json.load(f)
            if 0 <= conv_index < len(all_rows):
                return all_rows[conv_index]

    cache_file = os.path.join(cache_dir, f"beam_{split}_conv_{conv_index}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            return json.load(f)

    url = BEAM_HF_API.format(split=split, offset=conv_index, limit=1)
    req = urllib.request.Request(url, headers={"User-Agent": "smriti-eval/1.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    row = data["rows"][0]["row"]
    with open(cache_file, "w") as f:
        json.dump(row, f)

    return row


def extract_turn_ids(memories) -> List[int]:
    """Extract turn IDs from SMRITI memory content headers [Turn X | ...]."""
    ids = []
    for m in memories:
        match = re.search(r"\[Turn\s+(\d+)", m.content)
        if match:
            ids.append(int(match.group(1)))
    return ids


def parse_ground_truth_ids(src_raw: Any) -> Set[int]:
    """Normalize source_chat_ids from BEAM question metadata, recursively flattening nested structures."""
    if src_raw is None:
        return set()
    res = set()
    def _flatten(x):
        if isinstance(x, (list, tuple, set)):
            for item in x:
                _flatten(item)
        elif isinstance(x, dict):
            for v in x.values():
                _flatten(v)
        elif isinstance(x, int):
            res.add(x)
        elif isinstance(x, str) and x.isdigit():
            res.add(int(x))
    _flatten(src_raw)
    return res


# ── Single Conversation Evaluation ───────────────────────────────────────────

def evaluate_single_conversation(
    conv_data: Dict[str, Any],
    conv_index: int,
    top_k: int = 10,
    max_memory_chars: int = 0,
    e2e: bool = False,
    answer_client: Optional[EvalLLMClient] = None,
    judge_client: Optional[EvalLLMClient] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    conv_id = conv_data["conversation_id"]
    seed = conv_data["conversation_seed"]
    chat = conv_data["chat"]
    pq = conv_data["probing_questions"]
    if isinstance(pq, str):
        pq = eval(pq)

    title = seed.get("title", f"Conversation {conv_index}")
    category_name = seed.get("category", "General")

    # 1. Ingestion Phase
    temp_dir = tempfile.mkdtemp(prefix=f"smriti_beam_{conv_index}_")
    config = SmritiConfig(
        storage_path=temp_dir,
        episode_buffer_trigger=100000,
        retrieval_top_k=top_k,
    )
    smriti = SMRITI(config)

    t_start_ingest = time.perf_counter()
    turn_count = 0
    for batch in chat:
        for turn in batch:
            tid = turn["id"]
            time_anchor = turn.get("time_anchor", "N/A")
            role = turn.get("role", "user").upper()
            content = turn.get("content", "")
            formatted_text = f"[Turn {tid} | Time: {time_anchor} | {role}]: {content}"
            source = MemorySource.USER_STATED if role == "USER" else MemorySource.DIRECT
            smriti.encode(formatted_text, source=source, use_llm=False, force=True)
            turn_count += 1

    t_ingest = time.perf_counter() - t_start_ingest

    # 2. Probing Phase
    evaluated_cases = []
    category_hit1 = defaultdict(list)
    category_hit5 = defaultdict(list)
    category_hit10 = defaultdict(list)
    category_recall10 = defaultdict(list)
    category_mrr = defaultdict(list)
    category_e2e = defaultdict(list)

    search_latencies_ms: List[float] = []
    answer_latencies_ms: List[float] = []
    judge_latencies_ms: List[float] = []
    context_token_counts: List[int] = []
    prompt_token_counts: List[int] = []
    tokenizer_name = "approx_chars_div_4"

    for category in CATEGORIES:
        questions = pq.get(category, [])
        for idx, q in enumerate(questions):
            question_text = q["question"]
            gt_ids = parse_ground_truth_ids(q.get("source_chat_ids"))
            rubric = q.get("rubric", [])
            reference_answer = extract_reference_answer(q)

            t0 = time.perf_counter()
            recalled_memories = smriti.recall(question_text, top_k=top_k)
            t_recall = time.perf_counter() - t0
            t_recall_ms = t_recall * 1000.0
            search_latencies_ms.append(t_recall_ms)

            context_text = build_context_text(recalled_memories, max_memory_chars=max_memory_chars)
            ctx_toks, tokenizer_name = count_tokens(context_text)
            context_token_counts.append(ctx_toks)

            answer_prompt = build_answer_prompt(question_text, context_text)
            prompt_toks, _ = count_tokens(answer_prompt)
            prompt_token_counts.append(prompt_toks)

            retrieved_turn_ids = extract_turn_ids(recalled_memories)

            # Abstention questions intentionally have no source turns
            is_abstention = (len(gt_ids) == 0)
            if is_abstention:
                hit1, hit5, hit10, recall10, mrr = 1.0, 1.0, 1.0, 1.0, 1.0
            else:
                hit1 = 1.0 if (retrieved_turn_ids and retrieved_turn_ids[0] in gt_ids) else 0.0
                hit5 = 1.0 if any(tid in gt_ids for tid in retrieved_turn_ids[:5]) else 0.0
                hit10 = 1.0 if any(tid in gt_ids for tid in retrieved_turn_ids[:top_k]) else 0.0
                overlap = gt_ids.intersection(set(retrieved_turn_ids[:top_k]))
                recall10 = len(overlap) / len(gt_ids) if gt_ids else 1.0

                mrr = 0.0
                for rank, tid in enumerate(retrieved_turn_ids, start=1):
                    if tid in gt_ids:
                        mrr = 1.0 / rank
                        break

            category_hit1[category].append(hit1)
            category_hit5[category].append(hit5)
            category_hit10[category].append(hit10)
            category_recall10[category].append(recall10)
            category_mrr[category].append(mrr)

            case_record: Dict[str, Any] = {
                "category": category,
                "question": question_text,
                "ground_truth_turn_ids": list(gt_ids),
                "retrieved_turn_ids": retrieved_turn_ids,
                "hit@1": hit1,
                "hit@5": hit5,
                "hit@10": hit10,
                "recall@10": recall10,
                "mrr": mrr,
                "latency_sec": t_recall,
                "search_latency_ms": round(t_recall_ms, 2),
                "context_tokens": ctx_toks,
                "prompt_tokens": prompt_toks,
                "rubric": rubric,
            }

            if e2e and answer_client is not None and judge_client is not None:
                try:
                    hypothesis, ans_ms = answer_client.generate(
                        answer_prompt, temperature=0.0, max_tokens=2048, json_mode=False
                    )
                    answer_latencies_ms.append(ans_ms)

                    verdict, jdg_ms = judge_e2e_answer(
                        judge_client=judge_client,
                        category=category,
                        question=question_text,
                        reference=reference_answer,
                        rubric=rubric,
                        hypothesis=hypothesis,
                    )
                    judge_latencies_ms.append(jdg_ms)
                except Exception as exc:
                    hypothesis = f"[ERROR: {exc}]"
                    ans_ms = 0.0
                    jdg_ms = 0.0
                    verdict = {"score": 0, "label": "incorrect", "explanation": f"LLM call error: {exc}"}

                category_e2e[category].append(float(verdict["score"]))

                case_record.update({
                    "reference_answer": reference_answer,
                    "hypothesis": hypothesis,
                    "e2e_score": verdict["score"],
                    "e2e_label": verdict["label"],
                    "e2e_explanation": verdict["explanation"],
                    "answer_latency_ms": round(ans_ms, 2),
                    "judge_latency_ms": round(jdg_ms, 2),
                })
                if verbose:
                    mark = "✓" if verdict["score"] == 1 else "✗"
                    print(
                        f"    {mark} [{category:24s}] hit@10={int(hit10)} | "
                        f"search={t_recall_ms:5.1f}ms | ctx={ctx_toks:4d}tok | "
                        f"ans={ans_ms/1000:4.1f}s | {verdict['explanation'][:65]}",
                        flush=True,
                    )

            evaluated_cases.append(case_record)

    all_hit1 = [h for hs in category_hit1.values() for h in hs]
    all_hit5 = [h for hs in category_hit5.values() for h in hs]
    all_hit10 = [h for hs in category_hit10.values() for h in hs]
    all_recall10 = [r for rs in category_recall10.values() for r in rs]
    all_mrr = [m for ms in category_mrr.values() for m in ms]
    all_e2e = [e for es in category_e2e.values() for e in es]

    search_stats = calculate_latency_stats(search_latencies_ms)
    avg_ctx_tokens = round(sum(context_token_counts) / len(context_token_counts)) if context_token_counts else 0
    avg_prompt_tokens = round(sum(prompt_token_counts) / len(prompt_token_counts)) if prompt_token_counts else 0

    conv_summary: Dict[str, Any] = {
        "conv_index": conv_index,
        "conv_id": conv_id,
        "domain": category_name,
        "title": title,
        "turns": turn_count,
        "questions": len(evaluated_cases),
        "ingest_time": t_ingest,
        "hit@1": sum(all_hit1) / len(all_hit1) if all_hit1 else 0,
        "hit@5": sum(all_hit5) / len(all_hit5) if all_hit5 else 0,
        "hit@10": sum(all_hit10) / len(all_hit10) if all_hit10 else 0,
        "recall@10": sum(all_recall10) / len(all_recall10) if all_recall10 else 0,
        "mrr": sum(all_mrr) / len(all_mrr) if all_mrr else 0,
        "search_latency_ms": search_stats,
        "avg_context_tokens": avg_ctx_tokens,
        "avg_prompt_tokens": avg_prompt_tokens,
        "tokenizer": tokenizer_name,
        "category_hit10": {cat: sum(category_hit10[cat]) / len(category_hit10[cat]) for cat in CATEGORIES if cat in category_hit10},
        "category_recall10": {cat: sum(category_recall10[cat]) / len(category_recall10[cat]) for cat in CATEGORIES if cat in category_recall10},
        "cases": evaluated_cases,
    }

    if e2e and all_e2e:
        e2e_acc = sum(all_e2e) / len(all_e2e)
        conv_summary["e2e_accuracy"] = e2e_acc
        conv_summary["e2e_correct"] = int(sum(all_e2e))
        conv_summary["category_e2e"] = {
            cat: sum(category_e2e[cat]) / len(category_e2e[cat])
            for cat in CATEGORIES if cat in category_e2e
        }
        conv_summary["answer_latency_ms"] = calculate_latency_stats(answer_latencies_ms)
        conv_summary["judge_latency_ms"] = calculate_latency_stats(judge_latencies_ms)
        conv_summary["memscore"] = f"{round(e2e_acc * 100, 1)}% / {search_stats['mean']:.1f}ms / {avg_ctx_tokens}tok"

    if verbose:
        e2e_str = f" | E2E: {conv_summary['e2e_accuracy']*100:5.1f}%" if e2e and all_e2e else ""
        print(
            f"[{conv_index+1:02d}] {title[:40]:40s} | Turns: {turn_count:4d} | "
            f"Hit@10: {conv_summary['hit@10']*100:5.1f}%{e2e_str} | "
            f"Search: {search_stats['mean']:5.1f}ms | Ctx: {avg_ctx_tokens:4d}tok | Ingest: {t_ingest:.1f}s",
            flush=True,
        )

    return conv_summary


# ── Full Split Evaluation Runner ─────────────────────────────────────────────

def run_full_beam_evaluation(
    split: str = "100K",
    conv_indices: Optional[List[int]] = None,
    top_k: int = 10,
    max_memory_chars: int = 0,
    e2e: bool = False,
    model: str = "qwen3.5:latest",
    judge_model: Optional[str] = None,
    ollama_url: str = "http://127.0.0.1:11434",
    disable_thinking: bool = True,
    num_ctx: int = 16384,
    api_base: Optional[str] = None,
    api_key_env: Optional[str] = None,
    rate_limit_delay: float = 0.0,
    output_path: Optional[str] = None,
    cache_dir: str = "data/beam_cache",
) -> Dict[str, Any]:
    if output_path is None:
        suffix = "_e2e" if e2e else "_full"
        output_path = f"results/beam_{split.lower()}{suffix}_results.json"

    judge_model_name = judge_model or model
    answer_client = (
        EvalLLMClient(
            model=model,
            ollama_url=ollama_url,
            disable_thinking=disable_thinking,
            num_ctx=num_ctx,
            timeout=300,
            api_base=api_base,
            api_key_env=api_key_env,
            rate_limit_delay=rate_limit_delay,
        )
        if e2e
        else None
    )
    judge_client = (
        EvalLLMClient(
            model=judge_model_name,
            ollama_url=ollama_url,
            disable_thinking=disable_thinking,
            num_ctx=num_ctx,
            timeout=300,
            api_base=api_base,
            api_key_env=api_key_env,
            rate_limit_delay=rate_limit_delay,
        )
        if e2e
        else None
    )

    print("=" * 106)
    mode_label = f"E2E QA + Judge ({model} / judge={judge_model_name})" if e2e else "Retrieval-Only"
    print(f"STARTING BEAM BENCHMARK EVALUATION ({split} Split | Mode: {mode_label})")
    print("=" * 106)

    total_in_split = 20 if split == "100K" else 35
    if conv_indices is None:
        conv_indices = list(range(total_in_split))

    print(f"Evaluating {len(conv_indices)} conversation(s) from {split} split (top_k={top_k}).\n")

    t_global_start = time.perf_counter()
    conv_results = []

    category_accs_hit10 = defaultdict(list)
    category_accs_recall10 = defaultdict(list)
    category_accs_e2e = defaultdict(list)

    all_search_ms: List[float] = []
    all_answer_ms: List[float] = []
    all_judge_ms: List[float] = []
    all_ctx_tokens: List[int] = []
    all_prompt_tokens: List[int] = []

    for idx in conv_indices:
        try:
            conv = fetch_beam_conversation(split=split, conv_index=idx, cache_dir=cache_dir)
        except Exception as e:
            print(f"[{idx+1:02d}] ERROR fetching conversation: {e}")
            continue

        res = evaluate_single_conversation(
            conv,
            conv_index=idx,
            top_k=top_k,
            max_memory_chars=max_memory_chars,
            e2e=e2e,
            answer_client=answer_client,
            judge_client=judge_client,
            verbose=True,
        )
        conv_results.append(res)

        for case in res["cases"]:
            all_search_ms.append(case["search_latency_ms"])
            all_ctx_tokens.append(case["context_tokens"])
            all_prompt_tokens.append(case["prompt_tokens"])
            if "answer_latency_ms" in case:
                all_answer_ms.append(case["answer_latency_ms"])
            if "judge_latency_ms" in case:
                all_judge_ms.append(case["judge_latency_ms"])

        for cat, acc in res["category_hit10"].items():
            category_accs_hit10[cat].append(acc)
        for cat, rec in res["category_recall10"].items():
            category_accs_recall10[cat].append(rec)
        if "category_e2e" in res:
            for cat, acc in res["category_e2e"].items():
                category_accs_e2e[cat].append(acc)

        # Incremental save after each conversation
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({
                "benchmark": "BEAM",
                "split": split,
                "mode": "e2e" if e2e else "retrieval",
                "completed_conversations": len(conv_results),
                "conversations": conv_results,
            }, f, indent=2)

    t_global = time.perf_counter() - t_global_start

    # Global aggregates
    total_turns = sum(c["turns"] for c in conv_results)
    total_questions = sum(c["questions"] for c in conv_results)
    total_ingest_sec = sum(c["ingest_time"] for c in conv_results)
    mean_hit1 = sum(c["hit@1"] for c in conv_results) / len(conv_results)
    mean_hit5 = sum(c["hit@5"] for c in conv_results) / len(conv_results)
    mean_hit10 = sum(c["hit@10"] for c in conv_results) / len(conv_results)
    mean_recall10 = sum(c["recall@10"] for c in conv_results) / len(conv_results)
    mean_mrr = sum(c["mrr"] for c in conv_results) / len(conv_results)

    search_stats = calculate_latency_stats(all_search_ms)
    avg_ctx_tokens = round(sum(all_ctx_tokens) / len(all_ctx_tokens)) if all_ctx_tokens else 0
    avg_prompt_tokens = round(sum(all_prompt_tokens) / len(all_prompt_tokens)) if all_prompt_tokens else 0

    mean_e2e: Optional[float] = None
    memscore: Optional[str] = None
    memscore_components: Optional[Dict[str, Any]] = None

    if e2e and any("e2e_accuracy" in c for c in conv_results):
        e2e_scores = [case["e2e_score"] for c in conv_results for case in c["cases"] if "e2e_score" in case]
        mean_e2e = sum(e2e_scores) / len(e2e_scores) if e2e_scores else 0.0
        quality_pct = round(mean_e2e * 100, 1)
        memscore_components = {
            "quality": quality_pct,
            "latencyMs": search_stats["mean"],
            "medianLatencyMs": search_stats["median"],
            "contextTokens": avg_ctx_tokens,
        }
        memscore = f"{quality_pct}% / {search_stats['mean']:.1f}ms / {avg_ctx_tokens}tok"

    print("\n" + "=" * 88)
    print(f"FINAL BEAM BENCHMARK RESULTS SUMMARY — SMRITI ({split} | {mode_label})")
    print("=" * 88)
    print(f"Total Conversations Evaluated: {len(conv_results)}")
    print(f"Total Dialogue Turns:          {total_turns:,}")
    print(f"Total Probing Questions:       {total_questions:,}")
    print(f"Total Benchmark Time:          {t_global:.1f}s ({t_global/60:.2f} min)")
    print(f"Ingest Throughput:             {(total_turns/total_ingest_sec):.1f} turns/sec ($0.00 API cost)")
    print("-" * 88)
    print(f"Retrieval Hit@1:               {mean_hit1*100:6.2f}%")
    print(f"Retrieval Hit@5:               {mean_hit5*100:6.2f}%")
    print(f"Retrieval Hit@10:              {mean_hit10*100:6.2f}%")
    print(f"Retrieval Recall@10:           {mean_recall10*100:6.2f}%")
    print(f"Retrieval MRR:                 {mean_mrr:6.3f}")
    print("-" * 88)
    print(f"Search Latency (mean/med/p95): {search_stats['mean']:.1f}ms / {search_stats['median']:.1f}ms / {search_stats['p95']:.1f}ms")
    print(f"Avg Context Tokens Sent:       {avg_ctx_tokens:,} tok (Prompt total: {avg_prompt_tokens:,} tok)")
    if mean_e2e is not None:
        print(f"End-to-End QA Accuracy:        {mean_e2e*100:6.2f}%")
        print(f"MemScore (SMRITI):             {memscore}")
        if split in SUPERMEMORY_BEAM_REF:
            ref = SUPERMEMORY_BEAM_REF[split]
            print(f"MemScore (Supermemory ref):    {ref['accuracy']*100:.1f}% / {ref['latency_ms']}ms / {ref['context_tokens']}tok")
    print("=" * 88)

    print("\nCategory Breakdown Across All Conversations:")
    if e2e:
        print(f"{'Category':28s} {'E2E QA':10s} {'Hit@10':10s} {'Recall@10':12s}")
        print("-" * 64)
    else:
        print(f"{'Category':28s} {'Hit@10':10s} {'Recall@10':12s}")
        print("-" * 52)

    category_summary: Dict[str, Any] = {}
    for cat in CATEGORIES:
        if cat in category_accs_hit10:
            h10 = sum(category_accs_hit10[cat]) / len(category_accs_hit10[cat]) * 100
            rec = sum(category_accs_recall10[cat]) / len(category_accs_recall10[cat]) * 100
            entry: Dict[str, Any] = {"hit@10": h10 / 100, "recall@10": rec / 100}
            if e2e and cat in category_accs_e2e:
                e2e_c = sum(category_accs_e2e[cat]) / len(category_accs_e2e[cat]) * 100
                entry["e2e_accuracy"] = e2e_c / 100
                print(f"{cat:28s} {e2e_c:6.1f}%    {h10:6.1f}%    {rec:6.1f}%")
            else:
                print(f"{cat:28s} {h10:6.1f}%    {rec:6.1f}%")
            category_summary[cat] = entry
    print("=" * 88)

    report: Dict[str, Any] = {
        "benchmark": "BEAM (Beyond a Million Tokens)",
        "split": split,
        "mode": "e2e" if e2e else "retrieval",
        "answering_model": model if e2e else None,
        "judge_model": judge_model_name if e2e else None,
        "top_k": top_k,
        "total_conversations": len(conv_results),
        "total_turns": total_turns,
        "total_questions": total_questions,
        "total_time_seconds": t_global,
        "ingest_turns_per_sec": round(total_turns / total_ingest_sec, 2) if total_ingest_sec > 0 else 0,
        "metrics": {
            "overall_hit@1": mean_hit1,
            "overall_hit@5": mean_hit5,
            "overall_hit@10": mean_hit10,
            "overall_recall@10": mean_recall10,
            "overall_mrr": mean_mrr,
            "overall_e2e_accuracy": mean_e2e,
        },
        "latency_ms": {
            "search": search_stats,
            "answer": calculate_latency_stats(all_answer_ms) if all_answer_ms else None,
            "judge": calculate_latency_stats(all_judge_ms) if all_judge_ms else None,
        },
        "tokens": {
            "avg_context_tokens": avg_ctx_tokens,
            "avg_prompt_tokens": avg_prompt_tokens,
            "total_context_tokens": sum(all_ctx_tokens),
            "tokenizer": conv_results[0]["tokenizer"] if conv_results else "approx_chars_div_4",
        },
        "memscore": memscore,
        "memscore_components": memscore_components,
        "supermemory_reference": SUPERMEMORY_BEAM_REF.get(split),
        "by_category": category_summary,
        "conversations": conv_results,
    }

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull benchmark results saved to {output_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate SMRITI on BEAM benchmark (Retrieval & E2E MemScore)")
    parser.add_argument("--split", type=str, default="100K", choices=["100K", "500K", "1M"], help="BEAM split")
    parser.add_argument("--conv-index", type=int, default=None, help="Single conversation index to evaluate")
    parser.add_argument("--all", action="store_true", help="Evaluate all conversations in the split")
    parser.add_argument("--start", type=int, default=0, help="Start conversation index")
    parser.add_argument("--end", type=int, default=None, help="End conversation index (exclusive)")
    parser.add_argument("--top-k", type=int, default=10, help="Top K memories to retrieve")
    parser.add_argument("--max-memory-chars", type=int, default=0, help="Max chars per retrieved memory (0 = unlimited)")
    parser.add_argument("--e2e", action="store_true", help="Run End-to-End QA + LLM Judge + MemScore")
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3.5:latest",
        help="Answering LLM (e.g. groq/llama-3.3-70b-versatile, openrouter/meta-llama/llama-3.3-70b-instruct:free, cerebras/llama-3.3-70b, github/gpt-4o-mini, gemini-2.5-flash, gpt-4o-mini, or Ollama model)",
    )
    parser.add_argument("--judge-model", type=str, default=None, help="Judge LLM (defaults to --model)")
    parser.add_argument("--api-base", type=str, default=None, help="Custom OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", type=str, default=None, help="Env var name holding API key for custom --api-base")
    parser.add_argument("--rate-limit-delay", type=float, default=0.0, help="Seconds to pause between cloud LLM calls (recommended: 4-6s on free tiers like Groq/Gemini)")
    parser.add_argument("--ollama-url", type=str, default="http://127.0.0.1:11434", help="Local Ollama base URL")
    parser.add_argument("--num-ctx", type=int, default=16384, help="Ollama context window size (num_ctx)")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable thinking tokens on Ollama reasoning models")
    parser.add_argument("--output", type=str, default=None, help="Path to save output JSON")
    parser.add_argument("--cache-dir", type=str, default="data/beam_cache", help="Directory to cache BEAM rows")
    args = parser.parse_args()

    total_default = 20 if args.split == "100K" else 35
    if args.conv_index is not None:
        conv_indices = [args.conv_index]
    elif args.all:
        conv_indices = list(range(total_default))
    elif args.end is not None:
        conv_indices = list(range(args.start, args.end))
    else:
        conv_indices = list(range(args.start, total_default))

    run_full_beam_evaluation(
        split=args.split,
        conv_indices=conv_indices,
        top_k=args.top_k,
        max_memory_chars=args.max_memory_chars,
        e2e=args.e2e,
        model=args.model,
        judge_model=args.judge_model,
        ollama_url=args.ollama_url,
        disable_thinking=not args.enable_thinking,
        num_ctx=args.num_ctx,
        api_base=args.api_base,
        api_key_env=args.api_key_env,
        rate_limit_delay=args.rate_limit_delay,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
