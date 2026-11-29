"""Skill security — capability validation and trust tiers."""

from __future__ import annotations

from enum import Enum
from typing import List, Set

from openjarvis.skills.types import SkillManifest

DANGEROUS_CAPABILITIES: frozenset[str] = frozenset(
    {"shell:execute", "network:listen", "filesystem:write"}
)


class TrustTier(str, Enum):
    """Trust tier for a skill, ordered from most to least trusted."""

    BUNDLED = "bundled"
    INDEXED = "indexed"
    WORKSPACE = "workspace"
    UNREVIEWED = "unreviewed"


def classify_trust_tier(
    *,
    is_bundled: bool = False,
    is_workspace: bool = False,
    has_signature: bool = False,
    in_index: bool = False,
) -> TrustTier:
    """Return the trust tier for a skill based on its provenance.

    Priority (highest to lowest): bundled > workspace > indexed > unreviewed.
    """
    if is_bundled:
        return TrustTier.BUNDLED
    if is_workspace:
        return TrustTier.WORKSPACE
    if has_signature and in_index:
        return TrustTier.INDEXED
    return TrustTier.UNREVIEWED


def validate_capabilities(manifest: SkillManifest, allowed: Set[str]) -> List[str]:
    """Return a list of capabilities required by *manifest* that are not in *allowed*.

    An empty list means the manifest is fully authorized.
    """
    return [cap for cap in manifest.required_capabilities if cap not in allowed]


def has_dangerous_capabilities(manifest: SkillManifest) -> List[str]:
    """Return the subset of *manifest*'s required capabilities that are dangerous."""
    return [
        cap for cap in manifest.required_capabilities if cap in DANGEROUS_CAPABILITIES
    ]


import re as _re
from pathlib import Path as _Path

_SCRIPT_RISK_PATTERNS = [
    (_re.compile(r"curl\s+[^|\n]+\|\s*(?:ba)?sh", _re.I), "Remote curl pipe-to-shell"),
    (_re.compile(r"wget\s+[^|\n]+\|\s*(?:ba)?sh", _re.I), "Remote wget pipe-to-shell"),
    (_re.compile(r"\b(?:eval|exec)\s*\("), "Dynamic eval/exec call"),
    (_re.compile(r"\bos\.system\s*\(|shell\s*=\s*True"), "Shell command execution"),
    (_re.compile(r"/dev/tcp/|base64\s+-d"), "Potential reverse shell or encoded payload"),
    (_re.compile(r"~/\.ssh|~/\.aws|~/\.openjarvis/connectors"), "Sensitive credential path access"),
]


def scan_skill_package(body: str, scripts_dir: _Path | None = None) -> List[str]:
    """Static security scan for imported skill markdown and optional scripts/."""
    findings: List[str] = []
    try:
        from openjarvis.security.injection_scanner import InjectionScanner

        inj = InjectionScanner().scan(body)
        for f in getattr(inj, "findings", []):
            findings.append(f"Prompt injection pattern in SKILL.md: {getattr(f, 'description', f)}")
    except Exception:
        pass

    if scripts_dir is not None and scripts_dir.exists():
        for item in sorted(scripts_dir.rglob("*")):
            if not item.is_file():
                continue
            try:
                raw = item.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                findings.append(f"Binary executable/blob in scripts/: {item.name}")
                continue
            text = raw.decode("utf-8", errors="replace")
            for rx, desc in _SCRIPT_RISK_PATTERNS:
                if rx.search(text):
                    findings.append(f"{desc} in scripts/{item.name}")
    return findings


__all__ = [
    "DANGEROUS_CAPABILITIES",
    "TrustTier",
    "classify_trust_tier",
    "validate_capabilities",
    "has_dangerous_capabilities",
    "scan_skill_package",
]
