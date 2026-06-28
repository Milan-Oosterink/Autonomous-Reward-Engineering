"""
Wrapper for the Gemini client using the official google-genai SDK.
"""
from __future__ import annotations

import logging
import time

import google.genai as genai
from google.genai import types, errors

from eureka.config import (
    GEMINI_API_KEY, GEMINI_MODEL,
    MAX_CANDIDATES_PER_REQUEST,
)

logger = logging.getLogger(__name__)

# minimum time between consecutive API calls to stay within the 5 RPM free tier limit
_MIN_CALL_INTERVAL_S = 60.0 / 5 + 0.2

_RETRY_WAIT_INITIAL_S = 5
_MAX_RETRY_WAIT_S = 120

class GeminiClient:
    """
    Thin wrapper around the google-genai SDK's generate_content call.
    """

    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model: str = GEMINI_MODEL,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set"
            )
        self._model = model
        self._last_call_t = 0.0
        self._client = genai.Client(api_key = api_key)

    # public interface

    def generate(self, prompt: str, temperature: float = 0.9) -> str:
        return self.generate_batch(prompt, n = 1, temperature = temperature)[0]

    def generate_batch(
        self,
        prompt: str,
        n: int = MAX_CANDIDATES_PER_REQUEST,
        temperature: float = 0.9,
    ) -> list[str]:
        # split the request into batches of MAX_CANDIDATES_PER_REQUEST
        if n <= 0:
            return []

        results: list[str] = []
        remaining = n

        while remaining > 0:
            batch_n = min(remaining, MAX_CANDIDATES_PER_REQUEST)
            texts = self._call(prompt, candidate_count = batch_n, temperature = temperature)
            results.extend(texts)
            remaining -= batch_n

        return results[:n] # trim in case _call returned fewer

    # internal

    def _call(
        self,
        prompt: str,
        candidate_count: int   = 1,
        temperature: float = 0.9,
    ) -> list[str]:
        # single API call to generate candidate_count candidates
        config = types.GenerateContentConfig(
            temperature = temperature,
            max_output_tokens = 8192,
            candidate_count = candidate_count,
        )

        attempt = 0
        wait = _RETRY_WAIT_INITIAL_S

        while True:
            self._rate_limit()
            try:
                response = self._client.models.generate_content(
                    model = self._model,
                    contents = prompt,
                    config = config,
                )

                texts = []
                for cand in response.candidates:
                    try:
                        text = cand.content.parts[0].text
                        if text:
                            texts.append(text)
                    except (AttributeError, IndexError):
                        logger.warning("Candidate had no text content, skipping")

                if not texts:
                    raise ValueError("All candidates somehow returned empty content")

                # pad with copies of the last result if fewer came back than requested
                # stupid solution but the LLM can apparently return fewer than requested
                while len(texts) < candidate_count:
                    texts.append(texts[-1])

                if attempt > 0:
                    logger.info("Gemini call succeeded after %d retries.", attempt)
                logger.debug(
                    "Gemini OK: requested %d candidates, got %d",
                    candidate_count, len(response.candidates),
                )
                return texts

            except errors.ClientError as exc:
                # stop on client error
                raise RuntimeError(
                    f"Gemini client error: {exc}"
                ) from exc

            except (errors.ServerError, errors.APIError, ValueError, Exception) as exc:
                attempt += 1
                logger.warning(
                    "Gemini attempt %d failed: %s. Retrying in %ds",
                    attempt, exc, wait,
                )
                time.sleep(wait)
                # double the wait time each time, then hold at the cap until success or termination
                wait = min(wait * 2, _MAX_RETRY_WAIT_S)

    def _rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_call_t
        gap = _MIN_CALL_INTERVAL_S - elapsed
        if gap > 0:
            logger.debug("Rate limit: sleeping %.1fs", gap)
            time.sleep(gap)
        self._last_call_t = time.monotonic()
