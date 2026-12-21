"""Adapt a System One HTTP choice service to the shared robot decision contract."""

from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from unisis.teleop.contracts import (
    Decision,
    DecisionRequest,
    decision_state,
)

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DecisionHTTPConfig:
    """The endpoint is the complete System One URL, not a chat API base URL."""

    endpoint: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 120.0
    model: str | None = None

    def __post_init__(self) -> None:
        url = urlsplit(self.endpoint)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or url.fragment
        ):
            raise ValueError(
                "Decision endpoint must be an HTTP(S) URL without userinfo or fragment."
            )
        if (
            isinstance(self.timeout_s, bool)
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("Decision timeout_s must be finite and positive.")
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model.strip()
        ):
            raise ValueError(
                "Decision model must be a nonempty string when configured."
            )

    @classmethod
    def from_env(cls, *, endpoint: str | None = None) -> DecisionHTTPConfig:
        return cls(
            endpoint=endpoint
            if endpoint is not None
            else os.environ.get(
                "UNISIS_DECISION_ENDPOINT", "http://127.0.0.1:18999/v1/systemone"
            ),
            api_key=os.environ.get("UNISIS_DECISION_API_KEY") or None,
            timeout_s=float(os.environ.get("UNISIS_DECISION_TIMEOUT_S", "120")),
            model=os.environ.get("UNISIS_DECISION_MODEL") or None,
        )


class DecisionHTTPBackend:
    """Use the server's typed choice and probabilities; never generate them locally."""

    def __init__(
        self,
        config: DecisionHTTPConfig,
        *,
        ui_pump: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.ui_pump = ui_pump
        self.served_model: str | None = None

    @classmethod
    def from_env(cls, *, endpoint: str | None = None) -> DecisionHTTPBackend:
        return cls(DecisionHTTPConfig.from_env(endpoint=endpoint))

    def metadata(self) -> dict[str, str]:
        url = urlsplit(self.config.endpoint)
        metadata = {
            "type": "system_one_http",
            "base_url": urlunsplit((url.scheme, url.netloc, url.path, "", "")),
        }
        model = self.served_model or self.config.model
        if model:
            metadata["model"] = model
        return metadata

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        request = Request(
            self.config.endpoint,
            data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        # One request per decision. Inference failures are not automatically replayed.
        try:
            with urlopen(request, timeout=self.config.timeout_s) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            exc.close()
            raise RuntimeError(f"Decision service returned HTTP {exc.code}.") from None
        except URLError as exc:
            raise ConnectionError("Decision service request failed.") from exc
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("Decision response exceeds the size limit.")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Decision service must return a JSON object.")
        return result

    def decide(self, request: DecisionRequest) -> Decision:
        body = {
            "state": decision_state(request),
            "questions": {
                "next_action": {
                    "type": "choice",
                    "instructions": (
                        "Which action best advances task from the measured TCP position "
                        "and object_offsets_from_tcp_xyz_m, considering previous_feedback? "
                        "Choose hold if the task is satisfied or no action can advance it."
                    ),
                    "criteria": request.actions,
                }
            },
        }
        if self.config.model:
            body["model"] = self.config.model
        if self.ui_pump is None:
            result = self._post(body)
        else:
            future: Future[dict] = Future()

            def send() -> None:
                if not future.set_running_or_notify_cancel():
                    return
                try:
                    future.set_result(self._post(body))
                except BaseException as exc:
                    future.set_exception(exc)

            # A cancelled UI must not join an in-flight request, including at
            # interpreter exit. Only this caller decodes a response into an action;
            # a late response from this timeout-bounded daemon is discarded.
            threading.Thread(target=send, name="decision-http", daemon=True).start()
            try:
                while not future.done():
                    self.ui_pump()
                    try:
                        future.result(timeout=0.016)
                    except TimeoutError:
                        pass
                result = future.result()
            except BaseException:
                future.cancel()
                raise

        model = result.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Decision response must identify the served model.")
        # System One accepts but does not route the request's model field.
        if self.config.model is not None and model != self.config.model:
            raise ValueError(
                "Decision service returned a different model than configured."
            )
        if self.served_model is not None and model != self.served_model:
            raise ValueError(
                "Decision service changed the served model during this session."
            )
        answers = result.get("answers")
        answer = answers.get("next_action") if isinstance(answers, dict) else None
        if (
            not isinstance(answer, dict)
            or answer.get("type") != "choice"
            or "error" in answer
        ):
            raise ValueError("Decision response is missing a valid next_action choice.")
        action = answer.get("choice")
        if not isinstance(action, str) or action not in request.actions:
            raise ValueError(
                "Decision service selected an action outside the allowed set."
            )
        probabilities = answer.get("probabilities")
        if not isinstance(probabilities, dict) or set(probabilities) != set(
            request.actions
        ):
            raise ValueError(
                "Decision service must return probabilities for exactly the allowed actions."
            )
        for value in probabilities.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError("Decision service returned invalid probabilities.")
        # Scores are returned rounded by some deployments; tolerate rounding only.
        if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.001):
            raise ValueError("Decision action probabilities must sum to one.")
        if probabilities[action] < max(probabilities.values()):
            raise ValueError(
                "Decision choice does not match the highest action probability."
            )
        confidence = answer.get("confidence")
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("Decision service returned invalid confidence.")
        self.served_model = model
        return Decision(
            action_id=action,
            probabilities={key: float(value) for key, value in probabilities.items()},
            confidence=float(confidence) if confidence is not None else None,
        )
