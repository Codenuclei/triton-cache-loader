"""Bundle manifest schema, serialization, and SHA-256 artifact verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List

from triton_cache_loader.engine.exceptions import CorruptBundleError
from triton_cache_loader.probe.fingerprint import ArchFingerprint

SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0"})
VALID_ARTIFACT_KINDS = frozenset({"autotune", "binary", "metadata", "other"})
_ARCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_BINARY_SUFFIXES = frozenset(
    {
        ".cubin",
        ".ptx",
        ".hsaco",
        ".so",
        ".spv",
        ".llir",
        ".ttgir",
        ".ttir",
        ".amdgcn",
        ".bin",
        ".o",
    }
)


def classify_artifact_kind(relative_path: str) -> str:
    """Classify a Triton cache artifact path into a canonical bundle artifact kind."""
    lower = relative_path.lower()
    if lower.endswith(".autotune.json"):
        return "autotune"
    suffix = PurePosixPath(lower).suffix
    if suffix in _BINARY_SUFFIXES:
        return "binary"
    if suffix == ".json":
        return "metadata"
    return "other"


def _validate_relative_path(relative_path: str) -> str:
    """Validate and normalize a relative artifact path to safe POSIX form."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise CorruptBundleError("Artifact relative_path must be a non-empty string.")
    normalized = relative_path.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise CorruptBundleError(f"Artifact path must be relative, got: {relative_path!r}")
    raw_parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise CorruptBundleError(f"Unsafe relative artifact path: {relative_path!r}")
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or not posix.parts or any(part in ("..", ".", "") for part in posix.parts):
        raise CorruptBundleError(f"Unsafe relative artifact path: {relative_path!r}")
    return posix.as_posix()


def _reject_nonfinite_json(constant: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-finite JSON constant not allowed: {constant!r}")


def _validate_arch_fingerprint(arch: ArchFingerprint) -> None:
    """Validate ArchFingerprint field types and safe arch_id format."""
    if not isinstance(arch, ArchFingerprint):
        raise CorruptBundleError("Bundle manifest arch must be an ArchFingerprint.")
    for field_name in (
        "backend",
        "arch",
        "driver_version",
        "triton_version",
        "device_name",
        "os_name",
        "arch_tag",
        "arch_id",
    ):
        value = getattr(arch, field_name, None)
        if not isinstance(value, str):
            raise CorruptBundleError(
                f"Manifest 'arch.{field_name}' must be a string, got {type(value).__name__}."
            )
    if (
        ".." in arch.arch_id
        or ":" in arch.arch_id
        or "/" in arch.arch_id
        or "\\" in arch.arch_id
        or not _ARCH_ID_RE.fullmatch(arch.arch_id)
    ):
        raise CorruptBundleError(f"Invalid manifest 'arch.arch_id': {arch.arch_id!r}")
    if isinstance(arch.sm_count, bool) or not isinstance(arch.sm_count, int) or arch.sm_count < 0:
        raise CorruptBundleError(f"Invalid manifest 'arch.sm_count': {arch.sm_count!r}")
    if (
        isinstance(arch.cuda_driver_version, bool)
        or not isinstance(arch.cuda_driver_version, int)
        or arch.cuda_driver_version < 0
    ):
        raise CorruptBundleError(
            f"Invalid manifest 'arch.cuda_driver_version': {arch.cuda_driver_version!r}"
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ArtifactEntry:
    """Single file entry tracked in a Triton cache bundle manifest."""

    relative_path: str
    sha256: str
    size_bytes: int
    kind: str = "other"

    def __post_init__(self) -> None:
        normalized = _validate_relative_path(self.relative_path)
        object.__setattr__(self, "relative_path", normalized)
        if not isinstance(self.sha256, str) or len(self.sha256) != 64:
            raise CorruptBundleError(f"Invalid sha256 digest for {normalized!r}: {self.sha256!r}")
        try:
            int(self.sha256, 16)
        except ValueError as exc:
            raise CorruptBundleError(
                f"Non-hex sha256 digest for {normalized!r}: {self.sha256!r}"
            ) from exc
        object.__setattr__(self, "sha256", self.sha256.lower())
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise CorruptBundleError(
                f"Invalid size_bytes for {normalized!r}: {self.size_bytes!r}"
            )
        if not isinstance(self.kind, str) or not self.kind:
            raise CorruptBundleError(f"Invalid artifact kind for {normalized!r}: {self.kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize entry to a JSON-compatible dictionary."""
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArtifactEntry":
        """Deserialize and validate an ArtifactEntry from a dictionary."""
        if not isinstance(data, dict):
            raise CorruptBundleError("Artifact entry must be a JSON object.")
        required = ("relative_path", "sha256", "size_bytes")
        missing = [key for key in required if key not in data]
        if missing:
            raise CorruptBundleError(f"Artifact entry missing required fields: {missing}")
        rel_path = data["relative_path"]
        kind = data.get("kind") or (
            classify_artifact_kind(rel_path) if isinstance(rel_path, str) else "other"
        )
        return cls(
            relative_path=rel_path,
            sha256=data["sha256"],
            size_bytes=data["size_bytes"],
            kind=kind,
        )


@dataclass(frozen=True)
class BundleManifest:
    """Versioned manifest describing an architecture-synchronized Triton cache bundle."""

    created_at: str
    arch: ArchFingerprint
    artifacts: List[ArtifactEntry] = field(default_factory=list)
    autotune_keys: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise CorruptBundleError(
                f"Unsupported bundle manifest schema_version: {self.schema_version!r}"
            )
        if not isinstance(self.created_at, str) or not self.created_at.strip():
            raise CorruptBundleError("Bundle manifest created_at must be a non-empty string.")
        _validate_arch_fingerprint(self.arch)
        if isinstance(self.autotune_keys, bool) or not isinstance(self.autotune_keys, int) or self.autotune_keys < 0:
            raise CorruptBundleError(f"Invalid autotune_keys count: {self.autotune_keys!r}")
        if not isinstance(self.metadata, dict):
            raise CorruptBundleError("Bundle manifest metadata must be a dictionary.")
        seen_paths = set()
        validated_artifacts: List[ArtifactEntry] = []
        for item in self.artifacts:
            if not isinstance(item, ArtifactEntry):
                raise CorruptBundleError("Bundle manifest artifacts must be ArtifactEntry instances.")
            if item.relative_path in seen_paths:
                raise CorruptBundleError(f"Duplicate artifact entry: {item.relative_path!r}")
            seen_paths.add(item.relative_path)
            validated_artifacts.append(item)
        object.__setattr__(self, "artifacts", validated_artifacts)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize manifest to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "arch": self.arch.to_dict(),
            "autotune_keys": self.autotune_keys,
            "metadata": dict(self.metadata),
            "artifacts": [entry.to_dict() for entry in self.artifacts],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BundleManifest":
        """Deserialize and validate a BundleManifest from a dictionary."""
        if not isinstance(data, dict):
            raise CorruptBundleError("Bundle manifest must be a JSON object.")

        schema_version = data.get("schema_version")
        if not isinstance(schema_version, str) or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise CorruptBundleError(f"Unsupported or missing schema_version: {schema_version!r}")

        created_at = data.get("created_at")
        if not isinstance(created_at, str) or not created_at.strip():
            raise CorruptBundleError("Bundle manifest missing valid 'created_at'.")

        arch_raw = data.get("arch")
        if not isinstance(arch_raw, dict):
            raise CorruptBundleError("Bundle manifest missing 'arch' object.")
        try:
            arch = ArchFingerprint.from_dict(arch_raw)
        except (TypeError, ValueError) as exc:
            raise CorruptBundleError(f"Invalid 'arch' fingerprint in manifest: {exc}") from exc

        _validate_arch_fingerprint(arch)

        artifacts_raw = data.get("artifacts")
        if not isinstance(artifacts_raw, list):
            raise CorruptBundleError("Bundle manifest 'artifacts' must be a list.")
        artifacts = [ArtifactEntry.from_dict(item) for item in artifacts_raw]

        autotune_keys = data.get("autotune_keys", 0)
        if isinstance(autotune_keys, bool) or not isinstance(autotune_keys, int) or autotune_keys < 0:
            raise CorruptBundleError(f"Invalid autotune_keys count: {autotune_keys!r}")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise CorruptBundleError("Bundle manifest 'metadata' must be a JSON object.")

        return cls(
            schema_version=schema_version,
            created_at=created_at,
            arch=arch,
            artifacts=artifacts,
            autotune_keys=autotune_keys,
            metadata=dict(metadata),
        )

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize manifest to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, raw: str) -> "BundleManifest":
        """Parse and validate a BundleManifest from a JSON string."""
        try:
            data = json.loads(raw, parse_constant=_reject_nonfinite_json)
        except (json.JSONDecodeError, ValueError) as exc:
            raise CorruptBundleError(f"Invalid manifest JSON: {exc}") from exc
        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        """Atomically write manifest JSON to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json()
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=target.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "BundleManifest":
        """Load and validate a BundleManifest from a file path."""
        target = Path(path)
        try:
            raw = target.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise CorruptBundleError(f"Failed to read manifest {target}: {exc}") from exc
        return cls.from_json(raw)


def _resolve_artifacts_root(bundle_root: Path) -> Path:
    """Resolve either an artifacts root directly or a bundle directory containing artifacts/."""
    if (bundle_root / "manifest.json").is_file() and (bundle_root / "artifacts").is_dir():
        return bundle_root / "artifacts"
    return bundle_root


def verify_artifacts(bundle_root: Path, manifest: BundleManifest) -> None:
    """Verify all artifacts in manifest exist under bundle_root and match size and SHA-256."""
    root = Path(bundle_root)
    if not root.is_dir():
        raise CorruptBundleError(f"Bundle artifact root does not exist: {root}")

    artifacts_root = _resolve_artifacts_root(root)
    if not artifacts_root.is_dir():
        raise CorruptBundleError(f"Bundle artifacts directory missing: {artifacts_root}")

    resolved_root = artifacts_root.resolve()
    for entry in manifest.artifacts:
        rel_posix = _validate_relative_path(entry.relative_path)
        artifact_path = artifacts_root.joinpath(*PurePosixPath(rel_posix).parts)
        try:
            resolved_artifact = artifact_path.resolve()
            resolved_artifact.relative_to(resolved_root)
        except (OSError, ValueError) as exc:
            raise CorruptBundleError(
                f"Artifact path escapes bundle root: {entry.relative_path!r}"
            ) from exc

        if not artifact_path.is_file():
            raise CorruptBundleError(f"Missing bundle artifact: {entry.relative_path}")

        actual_size = artifact_path.stat().st_size
        if actual_size != entry.size_bytes:
            raise CorruptBundleError(
                f"Size mismatch for {entry.relative_path}: "
                f"expected {entry.size_bytes} bytes, found {actual_size}"
            )

        actual_sha = sha256_file(artifact_path)
        if actual_sha != entry.sha256:
            raise CorruptBundleError(
                f"SHA-256 mismatch for {entry.relative_path}: "
                f"expected {entry.sha256}, found {actual_sha}"
            )
