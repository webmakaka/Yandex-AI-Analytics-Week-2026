"""Private implementation details for the neutral lecture-facing model interface.
No vendor/model names appear in notebook outputs. Configuration comes from environment.
"""
import json
import os
from urllib.parse import urlparse
import requests
import numpy as np
try:
    from .model_settings import model_settings, read_api_key
except ImportError:
    from model_settings import model_settings, read_api_key


class LectureModel:
    display_name = 'Model'

    def __init__(self, settings=None):
        self._settings = model_settings() if settings is None else settings
        self._base = self._settings.get("LECTURE_API_URL", "").rstrip("/")
        self._key = read_api_key(self._settings)
        self._model = self._settings.get("LECTURE_MODEL_ID", "")
        self._protocol = self._settings.get("LECTURE_API_PROTOCOL", "chat_completions")
        self._embedding_model = self._settings.get("LECTURE_EMBEDDING_MODEL_ID", "")
        self._timeout = int(self._settings.get("LECTURE_API_TIMEOUT", "90"))
        if not 1 <= self._timeout <= 600:
            raise ValueError('API timeout must be between 1 and 600 seconds.')
        self.last_usage = {}

    def _post(self, route, body):
        url = urlparse(self._base)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError('Check the API URL in the local settings.')
        if not self._key:
            raise ValueError('No API key is configured.')
        headers = {"content-type": "application/json"}
        if self._protocol == "messages" and route == "messages":
            headers.update({"x-api-key": self._key, "anthropic-version": "2023-06-01"})
        else:
            headers["Authorization"] = "Bearer " + self._key
        try:
            response = requests.post(
                self._base + "/" + route, headers=headers, json=body,
                timeout=(10, self._timeout), allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError('The model could not be reached or the request timed out. Check the connection and try again.') from None
        if response.status_code != 200:
            hint = {401: 'Check the API key.', 402: "Check the balance and the key's spending limit.",
                    403: 'Check access to the model.', 404: 'Check the API URL and Model ID.',
                    429: 'Request limit reached. Try again later.'}.get(response.status_code, "")
            raise RuntimeError(f'The model call returned HTTP {response.status_code}. {hint}'.strip()) from None
        try:
            result = response.json()
        except ValueError:
            raise RuntimeError('The model returned an invalid response format.') from None
        if not isinstance(result, dict):
            raise RuntimeError('The model returned an invalid response format.')
        if result.get("error"):
            # Upstream errors may contain provider names or private request details.
            raise RuntimeError('The API reported a generation error. No response was saved. Try again.')
        usage = result.get("usage", {})
        self.last_usage = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
                           if isinstance(usage, dict) and isinstance(usage.get(k), (int, float))}
        return result

    def ask(self, prompt):
        if not self._model:
            raise ValueError('No model is selected in the local settings.')
        text = json.dumps(prompt, ensure_ascii=False)
        if self._protocol == "messages":
            result = self._post("messages", {
                "model": self._model, "max_tokens": 6000,
                "messages": [{"role": "user", "content": text}],
            })
            return "\n".join(block["text"] for block in result.get("content", [])
                             if block.get("type") == "text")
        if self._protocol != "chat_completions":
            raise ValueError('Unsupported protocol in the local settings.')
        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": text}],
        }
        if self._settings.get("LECTURE_JSON_MODE") == "1":
            body["response_format"] = {"type": "json_object"}
            body["messages"].insert(0, {"role": "system", "content": "Return a JSON object following the requested format. No Markdown fences."})
        if self._settings.get("LECTURE_MAX_TOKENS"):
            body["max_tokens"] = int(self._settings["LECTURE_MAX_TOKENS"])
        if self._settings.get("LECTURE_REASONING_EFFORT"):
            body["reasoning"] = {"effort": self._settings["LECTURE_REASONING_EFFORT"], "exclude": True}
        result = self._post("chat/completions", body)
        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError('The API returned no response text.') from None
        if choice.get("finish_reason") == "length":
            raise RuntimeError('The response reached the token limit and was not saved.')
        if choice.get("error") or choice.get("finish_reason") in {"error", "content_filter"}:
            raise RuntimeError('Generation did not finish; the response was not saved.')
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError('The model returned an empty response.')
        return content

    def embed(self, texts):
        if not self._embedding_model:
            raise ValueError('No embedding model is configured.')
        if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('Provide a nonempty list of texts to encode.')
        result = self._post("embeddings", {
            "model": self._embedding_model, "input": texts, "encoding_format": "float",
        })
        try:
            rows = sorted(result["data"], key=lambda item: item["index"])
            if (any(type(row["index"]) is not int for row in rows)
                    or [row["index"] for row in rows] != list(range(len(texts)))):
                raise ValueError
            vectors = np.asarray([row["embedding"] for row in rows], dtype=float)
        except (KeyError, TypeError, ValueError):
            raise ValueError('Invalid or incomplete embedding response.') from None
        if (vectors.ndim != 2 or not np.isfinite(vectors).all()
                or (np.linalg.norm(vectors, axis=1) == 0).any()):
            raise ValueError('Invalid vectors.')
        return vectors

    def __repr__(self):
        return 'LectureModel(Model)'
