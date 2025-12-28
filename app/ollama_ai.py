"""
Minimal Ollama client for local LLM inference.
Provides generate() and a low-level _make_request() used by admin prompt.

Enhancements:
- Default host/model from environment with safe fallbacks
- Auto model discovery via Ollama /api/tags
- Heuristic auto-selection of a more suitable model when the requested one
  is unavailable or errors occur
"""

from typing import Optional, Dict, Any, List, Tuple
import os
import requests
import re


class OllamaAI:
    def __init__(self, host: Optional[str] = None, model: Optional[str] = None, timeout: int = 30):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        # Prefer FOOTBALL_ADMIN_MODEL then OLLAMA_MODEL then a safe default
        self.model = model or os.environ.get("FOOTBALL_ADMIN_MODEL") or os.environ.get("OLLAMA_MODEL") or "llama3.1"
        self.timeout = timeout

    # ------------------------
    # Discovery and selection
    # ------------------------
    def list_installed_models(self) -> List[str]:
        """Query Ollama for installed models; returns a list of model names.

        Uses /api/tags which returns { models: [{ name, modified_at, ... }, ...] }.
        """
        try:
            url = f"{self.host}/api/tags"
            r = requests.get(url, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
            models = data.get("models", [])
            names = []
            for m in models:
                name = m.get("name")
                if isinstance(name, str):
                    names.append(name)
            return names
        except Exception:
            return []

    def _score_model(self, name: str) -> Tuple[int, int]:
        """Heuristic scoring: prefer newer llama3 variants, then high-quality popular models.

        Returns (primary_score, secondary_score) for sorting descending.
        """
        # Normalize
        n = name.lower()

        # Prefer llama3 family, weighted by version (3.2 > 3.1 > plain 3)
        llama32 = 3 if re.search(r"llama3(\.|:)2", n) else 0
        llama31 = 2 if re.search(r"llama3(\.|:)1", n) else 0
        llama3 = 1 if "llama3" in n else 0

        # Prefer 8b or larger variants when specified
        size_bonus = 1 if re.search(r"(8b|70b|405b|large)", n) else 0

        # Other families (rough ordering)
        qwen = 1 if "qwen" in n else 0
        mixtral = 1 if "mixtral" in n else 0
        mistral = 1 if "mistral" in n else 0

        primary = (llama32 * 100) + (llama31 * 80) + (llama3 * 60) + (mixtral * 40) + (mistral * 30) + (qwen * 20)
        secondary = size_bonus
        return primary, secondary

    def choose_best_model(self, candidates: List[str]) -> Optional[str]:
        """Choose the best model from installed candidates based on heuristic scoring."""
        if not candidates:
            return None
        ranked = sorted(candidates, key=lambda n: self._score_model(n), reverse=True)
        return ranked[0]

    def generate(self, prompt: str, system: Optional[str] = None, stream: bool = False, options: Optional[Dict[str, Any]] = None) -> str:
        """Call Ollama /api/generate to get a single response string."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if options:
            payload["options"] = options
        url = f"{self.host}/api/generate"
        r = requests.post(url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        # Non-stream returns a final 'response' field
        return data.get("response", "")

    def chat(self, messages: List[Dict[str, str]], stream: bool = False, options: Optional[Dict[str, Any]] = None) -> str:
        """Call Ollama /api/chat; messages is a list of {role, content}."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
        }
        if options:
            payload["options"] = options
        url = f"{self.host}/api/chat"
        r = requests.post(url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        # Combine last message content
        try:
            choices = data.get("message") or {}
            content = choices.get("content")
            return content or ""
        except Exception:
            return ""

    def _make_request(self, prompt: str) -> str:
        """Compatibility shim used by existing admin_prompt code."""
        # First attempt with current host/model
        try:
            return self.generate(prompt)
        except Exception as e:
            # Attempt auto-recovery: ensure default host, then find and switch to best available model
            last_error = str(e)

            # If host looks non-default, try default
            default_host = "http://127.0.0.1:11434"
            if self.host.rstrip("/") != default_host:
                self.host = default_host
                try:
                    return self.generate(prompt)
                except Exception as e2:
                    last_error = str(e2)

            # Discover installed models and choose best
            candidates = self.list_installed_models()
            best = self.choose_best_model(candidates)
            if best and best != self.model:
                # Update in-process environment for subsequent calls
                self.model = best
                os.environ["FOOTBALL_ADMIN_MODEL"] = best
                os.environ["OLLAMA_MODEL"] = best
                try:
                    return self.generate(prompt)
                except Exception as e3:
                    last_error = str(e3)

            return f"[Ollama error] {last_error}"
