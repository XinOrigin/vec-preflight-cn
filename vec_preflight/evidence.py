"""Agent Team evidence bundle validator for Virtual Embryo Challenge Track 2."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024

EVIDENCE_PATTERNS: dict[str, tuple[str, ...]] = {
    "trajectory": ("trajectory", "transcript", "session", "trace", "log"),
    "prompts": ("prompt", "prompts", "instruction"),
    "harness": ("harness", "runner", "agent", "workflow", "config"),
    "other": ("other", "artifact", "evidence"),
}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
]

TEXT_SUFFIXES: set[str] = {
    ".json", ".jsonl", ".txt", ".md", ".py", ".sh", ".yaml", ".yml",
    ".toml", ".log", ".csv", ".ipynb", ".cfg", ".ini", ".env", "",
}
CREDENTIAL_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}


@dataclass
class EvidenceReport:
    directory: str
    ok: bool
    detected_kinds: dict[str, list[str]] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_file(path: Path) -> str | None:
    words = [w for w in re.split(r"[^a-z0-9]+", path.name.lower()) if w]
    for kind, tokens in EVIDENCE_PATTERNS.items():
        if any(w in tokens or w.rstrip("s") in tokens for w in words):
            return kind
    return None


def _metadata_value(value: Any, key: str) -> str | None:
    if isinstance(value, dict):
        for name in (key, f"{key}_version", f"{key}_name"):
            if name in value:
                return _metadata_value(value[name], key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def validate_evidence_bundle(
    directory: str | Path,
    *,
    framework: str | None = None,
    model_version: str | None = None,
) -> EvidenceReport:
    """Inspect a local directory of Agent Team evidence files before uploading."""
    root = Path(directory)
    detected: dict[str, list[str]] = {kind: [] for kind in EVIDENCE_PATTERNS}
    issues: list[str] = []
    warnings: list[str] = []

    if not root.exists() or not root.is_dir():
        return EvidenceReport(str(root), False, detected, [f"Evidence directory not found: {root}"])

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(root).parts[:-1]
    )
    if not files:
        return EvidenceReport(str(root), False, detected, ["Evidence directory is empty; trajectory and additional evidence are required."])

    metadata_path = root / "metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            issues.append(f"Invalid metadata.json: {exc}")
        else:
            framework = framework or _metadata_value(metadata, "framework")
            model_version = model_version or _metadata_value(metadata, "model")

    if not framework:
        issues.append("Missing framework name; provide metadata.json 'framework' or --framework.")
    if not model_version:
        issues.append("Missing exact model version; provide metadata.json 'model_version' or --model-version.")

    total = 0
    for f in files:
        rel = str(f.relative_to(root))
        size = f.stat().st_size
        total += size
        if size == 0:
            issues.append(f"Empty evidence file: {rel}")
            continue
        if size > MAX_FILE_BYTES:
            issues.append(f"Evidence file exceeds 200 MiB limit ({rel}: {size} bytes).")

        if f != metadata_path:
            kind = _classify_file(f)
            if kind is not None:
                detected[kind].append(rel)

        suffix = f.suffix.lower()
        if suffix in CREDENTIAL_SUFFIXES or f.name.lower() in {"id_rsa", "id_ed25519", "id_ecdsa"}:
            issues.append(f"Credential file must not be uploaded: {rel}")
            continue
        if suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            issues.append(f"File is not valid UTF-8 ({rel}); binary evidence is not supported.")
            continue

        if suffix == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                issues.append(f"Invalid JSON in {rel}: {exc}")
        elif suffix == ".jsonl":
            for lineno, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    issues.append(f"Invalid JSONL at {rel}:{lineno}: {exc}")
                    break

        for secret_name, pat in SECRET_PATTERNS:
            if pat.search(text):
                issues.append(f"Potential secret ({secret_name}) found in {rel}; scrub before uploading.")

    if total > MAX_TOTAL_BYTES:
        issues.append(f"Evidence bundle exceeds 2 GiB total limit ({total} bytes).")
    if not detected["trajectory"]:
        issues.append("Agent Team rules require mandatory trajectory evidence.")
    if not any(detected[kind] for kind in ("prompts", "harness", "other")):
        issues.append("Agent Team rules require at least one additional evidence kind from prompts, harness, or other.")

    return EvidenceReport(str(root), not issues, detected, issues, warnings)
