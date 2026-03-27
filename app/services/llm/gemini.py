import os
import json
import time
from typing import List, Optional, Dict, Any

from google import genai

from .base import LLMBase


class Gemini(LLMBase):
    """
    LLM service backed by the Google Gemini API.

    Uses the google-genai SDK.
    Supports model fallback: if the primary model returns a 429 or quota error,
    the next model in `model_list` is tried automatically.
    """

    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        model_list: Optional[List[str]] = None,
        token_log_path: str = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError("Gemini requires an api_key (or GEMINI_API_KEY env var).")

        self.model_list = model_list or [self.model]
        self.max_tokens = max_tokens
        self.temperature = temperature

        self._client = genai.Client(api_key=self.api_key)

        self.token_log_path = token_log_path or os.getenv(
            "LLM_TOKEN_LOG_PATH", "llm_task_log.jsonl"
        )

        # Accumulators for per-task aggregation
        self._accumulated_stats = self._reset_accumulated_stats()

    @property
    def repo_id(self) -> str:
        """Alias for model name, for compatibility with HuggingFace interface."""
        return self.model

    def _count_tokens(self, model: str, text: str) -> int:
        """
        Count tokens for a given text using the Gemini API.
        
        Args:
            model: The model name (for interface compatibility)
            text: The text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        try:
            response = self._client.models.count_tokens(
                model=model,
                contents=text,
            )
            return response.total_tokens
        except Exception:
            # Fallback: rough estimate based on characters
            # ~4 chars per token is a reasonable approximation
            return len(text) // 4

    # ------------------------------------------------------------------ #
    #  Stats helpers                                                      #
    # ------------------------------------------------------------------ #

    def _reset_accumulated_stats(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0,
            "call_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "models_used": set(),
            "errors": [],
        }

    def _accumulate_stats(
        self,
        model: str,
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        latency_ms: int,
        success: bool,
        error: str = None,
    ) -> None:
        self._accumulated_stats["call_count"] += 1
        self._accumulated_stats["latency_ms"] += latency_ms
        self._accumulated_stats["models_used"].add(model)

        if success:
            self._accumulated_stats["success_count"] += 1
            if prompt_tokens is not None:
                self._accumulated_stats["prompt_tokens"] += prompt_tokens
            if completion_tokens is not None:
                self._accumulated_stats["completion_tokens"] += completion_tokens
            if prompt_tokens is not None and completion_tokens is not None:
                self._accumulated_stats["total_tokens"] += prompt_tokens + completion_tokens
        else:
            self._accumulated_stats["failure_count"] += 1
            if error:
                self._accumulated_stats["errors"].append(error)

    def flush_stats(self, files, nodes, relations) -> Dict[str, Any]:
        stats = self._accumulated_stats
        if stats["call_count"] == 0:
            return stats

        log_entry = {
            "ts": time.time(),
            "models_used": list(stats["models_used"]),
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "total_tokens": stats["total_tokens"],
            "total_latency_ms": stats["latency_ms"],
            "call_count": stats["call_count"],
            "success_count": stats["success_count"],
            "failure_count": stats["failure_count"],
            "files": files,
            "nodes": nodes,
            "relations": relations
        }

        if stats["errors"]:
            log_entry["errors"] = stats["errors"]

        self._append_jsonl(log_entry)

        result = stats.copy()
        result["models_used"] = list(result["models_used"])
        self._accumulated_stats = self._reset_accumulated_stats()
        return result

    def _append_jsonl(self, row: Dict[str, Any]) -> None:
        with open(self.token_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ #
    #  Core call                                                          #
    # ------------------------------------------------------------------ #

    def call(self, prompt: str) -> str:
        last_exc = None

        for model in self.model_list:
            t0 = time.time()
            prompt_tokens = None
            completion_tokens = None

            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "max_output_tokens": self.max_tokens,
                        "temperature": self.temperature,
                    },
                )

                latency_ms = int((time.time() - t0) * 1000)

                text = response.text

                # Extract token usage from usage_metadata
                if response.usage_metadata:
                    prompt_tokens = response.usage_metadata.prompt_token_count
                    completion_tokens = response.usage_metadata.candidates_token_count

                self._accumulate_stats(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    success=True,
                )

                return text

            except Exception as e:
                last_exc = e
                latency_ms = int((time.time() - t0) * 1000)

                self._accumulate_stats(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=None,
                    latency_ms=latency_ms,
                    success=False,
                    error=str(e),
                )

                msg = str(e)
                if "429" in msg or "quota" in msg.lower() or "Resource has been exhausted" in msg:
                    continue
                else:
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("Gemini: no models configured or all models failed")
