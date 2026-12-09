"""
SMRITI HTTP Bridge for Supermemory's MemoryBench (supermemoryai/memorybench)
----------------------------------------------------------------------------
Exposes isolated, container-scoped SMRITI memory instances over a lightweight
local HTTP/JSON API so TypeScript/Bun MemoryBench runs can evaluate SMRITI
head-to-head against Supermemory, Mem0, Zep, Filesystem, and RAG on
LongMemEval-S, LoCoMo, and ConvoMem using identical prompts, judges, and MemScore.

Usage:
  python3 benchmarks/memorybench_smriti/smriti_bridge.py --port 8765 --storage-dir /tmp/smriti_memorybench
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from smriti_memcore.core import SMRITI, SmritiConfig
from smriti_memcore.models import MemorySource


def _sanitize_tag(tag: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", tag or "default").strip("_")
    return (safe or "default")[:100]


class SmritiContainerManager:
    """Manages containerTag-isolated SMRITI instances with per-container locking."""

    def __init__(self, base_dir: str, top_k: int = 10, consolidate_on_ingest: bool = False):
        self.base_dir = base_dir
        self.top_k = top_k
        self.consolidate_on_ingest = consolidate_on_ingest
        os.makedirs(self.base_dir, exist_ok=True)
        self._global_lock = threading.Lock()
        self._instances: Dict[str, SMRITI] = {}
        self._locks: Dict[str, threading.RLock] = {}
        self._turn_counters: Dict[str, int] = {}

    def _get_lock(self, tag: str) -> threading.RLock:
        key = _sanitize_tag(tag)
        with self._global_lock:
            if key not in self._locks:
                self._locks[key] = threading.RLock()
            return self._locks[key]

    def _get_instance(self, tag: str) -> SMRITI:
        key = _sanitize_tag(tag)
        with self._global_lock:
            if key not in self._instances:
                storage_path = os.path.join(self.base_dir, key)
                os.makedirs(storage_path, exist_ok=True)
                cfg = SmritiConfig(
                    storage_path=storage_path,
                    episode_buffer_trigger=100000,
                    retrieval_top_k=self.top_k,
                )
                self._instances[key] = SMRITI(cfg)
                self._turn_counters.setdefault(key, 0)
            return self._instances[key]

    def ingest(self, container_tag: str, sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
        key = _sanitize_tag(container_tag)
        lock = self._get_lock(key)
        t0 = time.perf_counter()
        document_ids: List[str] = []

        with lock:
            smriti = self._get_instance(key)
            for session in sessions:
                session_id = str(session.get("sessionId") or f"session_{len(document_ids)}")
                meta = session.get("metadata") or {}
                session_date = meta.get("formattedDate") or meta.get("date") or "Unknown date"
                messages = session.get("messages") or []

                for msg in messages:
                    self._turn_counters[key] = self._turn_counters.get(key, 0) + 1
                    turn_id = self._turn_counters[key]
                    role = str(msg.get("role") or "user").upper()
                    speaker = msg.get("speaker") or role
                    timestamp = msg.get("timestamp") or session_date
                    content = str(msg.get("content") or "").strip()
                    if not content:
                        continue

                    formatted = (
                        f"[Turn {turn_id} | Session: {session_id} | Date: {timestamp} | {speaker}]: "
                        f"{content}"
                    )
                    source = MemorySource.USER_STATED if role == "USER" else MemorySource.DIRECT
                    smriti.encode(formatted, source=source, use_llm=False, force=True)

                document_ids.append(session_id)

            if self.consolidate_on_ingest:
                try:
                    smriti.consolidate(depth="light")
                except Exception:
                    pass

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "documentIds": document_ids,
            "turnsIngested": self._turn_counters.get(key, 0),
            "ingestDurationMs": elapsed_ms,
        }

    def search(self, container_tag: str, query: str, limit: int = 10) -> Dict[str, Any]:
        key = _sanitize_tag(container_tag)
        lock = self._get_lock(key)
        t0 = time.perf_counter()

        with lock:
            smriti = self._get_instance(key)
            memories = smriti.recall(query, top_k=limit)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results = []
        for idx, m in enumerate(memories):
            meta = getattr(m, "metadata", None) or {}
            created = getattr(m, "created_at", None)
            results.append({
                "id": str(getattr(m, "id", f"mem_{idx}")),
                "content": getattr(m, "content", ""),
                "score": float(getattr(m, "retrieval_score", 0.0) or getattr(m, "strength", 1.0) or 1.0),
                "pinned": bool(getattr(m, "pinned", False)),
                "room": str(getattr(m, "room_id", "") or ""),
                "createdAt": created.isoformat() if hasattr(created, "isoformat") else str(created or ""),
                "metadata": meta if isinstance(meta, dict) else {},
            })

        return {
            "results": results,
            "searchDurationMs": elapsed_ms,
        }

    def clear(self, container_tag: str) -> Dict[str, Any]:
        key = _sanitize_tag(container_tag)
        lock = self._get_lock(key)
        with lock:
            with self._global_lock:
                self._instances.pop(key, None)
                self._turn_counters.pop(key, None)
            storage_path = os.path.join(self.base_dir, key)
            if os.path.exists(storage_path):
                shutil.rmtree(storage_path, ignore_errors=True)
        return {"cleared": True, "containerTag": key}


def make_handler(manager: SmritiContainerManager):
    class BridgeHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Dict[str, Any]):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def log_message(self, fmt: str, *args):
            # Keep benchmark stdout clean
            return

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "provider": "smriti", "mode": "100% local"})
                return
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/ingest":
                    res = manager.ingest(
                        container_tag=body.get("containerTag", "default"),
                        sessions=body.get("sessions", []),
                    )
                    self._send_json(200, res)
                elif self.path == "/search":
                    res = manager.search(
                        container_tag=body.get("containerTag", "default"),
                        query=body.get("query", ""),
                        limit=int(body.get("limit") or 10),
                    )
                    self._send_json(200, res)
                elif self.path == "/clear":
                    res = manager.clear(container_tag=body.get("containerTag", "default"))
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return BridgeHandler


def main():
    parser = argparse.ArgumentParser(description="SMRITI HTTP bridge for MemoryBench")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument(
        "--storage-dir",
        type=str,
        default=os.path.join(tempfile.gettempdir(), "smriti_memorybench"),
        help="Root directory for container-isolated SMRITI databases",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Default top-K recall limit")
    parser.add_argument("--consolidate", action="store_true", help="Run light consolidation after ingest")
    args = parser.parse_args()

    manager = SmritiContainerManager(
        base_dir=args.storage_dir,
        top_k=args.top_k,
        consolidate_on_ingest=args.consolidate,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    print(f"[smriti-bridge] Listening on http://{args.host}:{args.port} (storage={args.storage_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
