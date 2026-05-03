import os
import json
import time
from typing import List, Optional, Dict, Any, Iterator

from openai import OpenAI

from .base import LLMBase


class OpenRouter(LLMBase):
    """
    LLM service backed by the OpenRouter API (https://openrouter.ai).
    
    Uses the OpenAI Python SDK pointed at OpenRouter's base URL.
    Supports model fallback: if the primary model returns a 402 (Payment Required),
    the next model in `model_list` is tried automatically.
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        model_list: Optional[List[str]] = None,
        token_log_path: str = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        timeout: float = 120.0,
    ):
        self.model = model or os.getenv("OPENROUTER_MODEL")
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")

        if not self.api_key:
            raise ValueError("OpenRouter requires an api_key (or OPENROUTER_API_KEY env var).")
        if not self.model and not model_list:
            raise ValueError("OpenRouter requires a model name or model_list.")

        self.model_list = model_list or [self.model]
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

        self._client = OpenAI(
            base_url=self.BASE_URL,
            api_key=self.api_key,
            timeout=self.timeout,
        )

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
        Estimate token count for a given text.
        
        OpenRouter doesn't have a dedicated token counting endpoint,
        so we use a rough estimate based on characters (~4 chars per token).
        
        Args:
            model: The model name (for interface compatibility)
            text: The text to count tokens for
            
        Returns:
            Estimated number of tokens in the text
        """
        # Rough estimate: ~4 characters per token for most models
        return len(text) // 4

    # ------------------------------------------------------------------ #
    #  Stats helpers (mirror HuggingFace implementation)                  #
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
                response = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )

                latency_ms = int((time.time() - t0) * 1000)

                text = response.choices[0].message.content

                if response.usage:
                    prompt_tokens = response.usage.prompt_tokens
                    completion_tokens = response.usage.completion_tokens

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
                if "402" in msg or "Payment Required" in msg:
                    continue
                else:
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("OpenRouter: no models configured or all models failed")

    # ------------------------------------------------------------------ #
    #  Streaming call                                                      #
    # ------------------------------------------------------------------ #

    def stream(self, prompt: str) -> Iterator[str]:
        """Stream the LLM response token-by-token.

        Yields each non-empty text delta as it arrives from the API.
        Mirrors the model-fallback and stats-tracking behaviour of call().

        Args:
            prompt: The full prompt string to send.

        Yields:
            str: Individual text chunks (deltas) from the model.

        Raises:
            The last exception if all models fail with a non-402 error.
        """
        last_exc = None

        for model in self.model_list:
            t0 = time.time()
            # Estimate prompt tokens upfront (streaming has no usage block mid-stream)
            prompt_tokens = self._count_tokens(model, prompt)
            completion_tokens = 0

            try:
                with self._client.chat.completions.stream(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                ) as stream_ctx:
                    for chunk in stream_ctx:
                        delta = chunk.choices[0].delta.content if chunk.choices else None
                        if delta:
                            completion_tokens += self._count_tokens(model, delta)
                            yield delta

                latency_ms = int((time.time() - t0) * 1000)
                self._accumulate_stats(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    success=True,
                )
                # Successful model — stop trying fallbacks
                return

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
                if "402" in msg or "Payment Required" in msg:
                    # Try next model in the fallback list
                    continue
                else:
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("OpenRouter: no models configured or all models failed")
