import json
import time
from typing import Any, Dict, Optional


class ProgressReporter:
    """Structured progress emitter for pipeline steps."""

    def __init__(self, *, run_id: Optional[str] = None, component: str = "workflow") -> None:
        self.run_id = run_id
        self.component = component

    def event(
        self,
        step: str,
        *,
        current: Optional[int] = None,
        total: Optional[int] = None,
        message: str = "",
        level: str = "info",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "ts": int(time.time()),
            "component": self.component,
            "step": step,
            "level": level,
        }
        if self.run_id:
            payload["run_id"] = self.run_id
        if current is not None:
            payload["current"] = current
        if total is not None:
            payload["total"] = total
        if message:
            payload["message"] = message
        if extra:
            payload.update(extra)
        print("[progress] " + json.dumps(payload, ensure_ascii=True), flush=True)

    def info(self, step: str, message: str, **kwargs: Any) -> None:
        self.event(step, message=message, level="info", extra=kwargs or None)

    def warn(self, step: str, message: str, **kwargs: Any) -> None:
        self.event(step, message=message, level="warn", extra=kwargs or None)

    def error(self, step: str, message: str, **kwargs: Any) -> None:
        self.event(step, message=message, level="error", extra=kwargs or None)
