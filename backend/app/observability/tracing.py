import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import sentry_sdk
from sentry_sdk.integrations.langchain import LangchainIntegration
from sentry_sdk.integrations.langgraph import LanggraphIntegration

from app.config import Settings


def initialize(settings: Settings, *, transport=None):
    """Explicit opt-in content capture; no dotenv content or settings objects in telemetry."""
    secrets = [
        settings.anthropic_api_key.get_secret_value(),
        settings.sentry_dsn.get_secret_value(),
    ]

    def scrub(event, hint):
        raw = json.dumps(event, default=str)
        for secret in secrets:
            if secret:
                raw = raw.replace(secret, "[REDACTED]")
        return json.loads(raw)

    sentry_sdk.init(
        dsn=settings.sentry_dsn.get_secret_value(),
        environment=settings.sentry_environment,
        traces_sample_rate=settings.sentry_traces_sample_rate,
        default_integrations=False,
        integrations=[LangchainIntegration(), LanggraphIntegration()],
        data_collection={
            "gen_ai": {
                "inputs": settings.sentry_capture_content,
                "outputs": settings.sentry_capture_content,
            },
            "stack_frame_variables": False,
            "user_info": False,
        },
        before_send=scrub,
        transport=transport,
    )


class Artifacts:
    def __init__(
        self, root: Path, run_id: str, capture_content: bool, *, execution_kind="unspecified"
    ):
        self.folder = root / run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.capture_content = capture_content
        self.execution_kind = execution_kind

    def write(self, category: str, metadata: dict, content=None):
        payload = {"category": category, **metadata}
        payload["execution_kind"] = self.execution_kind
        payload["recorded_at"] = datetime.now(timezone.utc).isoformat()
        if self.capture_content and content is not None:
            payload["content"] = content
        path = self.folder / f"{category}-{uuid4()}.json"
        # Exclusive creation: existing evidence is never overwritten.
        raw = json.dumps(payload, indent=2, default=str).encode()
        with path.open("xb") as stream:
            stream.write(raw)
        with path.with_suffix(".sha256").open("x") as checksum:
            checksum.write(hashlib.sha256(raw).hexdigest() + "\n")
        return path
