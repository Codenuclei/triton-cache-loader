"""Remote bundle store client supporting file:// mirrors and HTTP(S) endpoints."""

from __future__ import annotations

import http.client
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Optional

from triton_cache_loader.engine.exceptions import BundleNotFoundError, CorruptBundleError
from triton_cache_loader.store.local_store import LocalBundleStore, _validate_arch_id
from triton_cache_loader.store.manifest import BundleManifest, verify_artifacts

DEFAULT_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024 * 1024
_STREAM_CHUNK_BYTES = 64 * 1024


class RemoteFetchError(BundleNotFoundError):
    """Raised when a remote bundle store request fails after retries."""


class CircuitBreakerOpenError(BundleNotFoundError):
    """Raised when the remote store circuit breaker is open due to prior failures."""


class _RemoteNotFound(Exception):
    """Internal sentinel indicating a specific remote resource does not exist (404 / missing)."""


class _CircuitBreaker:
    """Thread-safe failure-threshold circuit breaker for remote store calls."""

    def __init__(self, failure_threshold: int = 3, reset_timeout_s: float = 30.0) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if reset_timeout_s < 0:
            raise ValueError("reset_timeout_s must be >= 0")
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None

    def allow_request(self) -> bool:
        """Return True if a remote request should be attempted."""
        with self._lock:
            if self._opened_at is None:
                return True
            if time.monotonic() - self._opened_at >= self.reset_timeout_s:
                return True
            return False

    def record_success(self) -> None:
        """Reset failure count and close the circuit."""
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        """Increment failure count and open the circuit when threshold is reached."""
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._opened_at = time.monotonic()

    @property
    def is_open(self) -> bool:
        """Return True if circuit is currently open and cooldown has not elapsed."""
        with self._lock:
            if self._opened_at is None:
                return False
            return (time.monotonic() - self._opened_at) < self.reset_timeout_s

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures


def _parse_file_base(base_url: str) -> Optional[Path]:
    """Convert a file:// URI or local filesystem path to a Path, or None for HTTP(S)."""
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme.lower()
    if scheme in ("http", "https"):
        return None
    if scheme == "file":
        if parsed.netloc and len(parsed.netloc) == 2 and parsed.netloc[1] == ":":
            return Path(f"{parsed.netloc}{parsed.path}")
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            return Path(f"//{parsed.netloc}{parsed.path}")
        return Path(urllib.request.url2pathname(parsed.path))
    if not scheme or (len(scheme) == 1 and len(base_url) >= 2 and base_url[1] == ":"):
        return Path(base_url).expanduser()
    raise ValueError(f"Unsupported remote store URL scheme: {parsed.scheme!r}")


class _RejectRedirectsHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects (301/302/303/307/308) to prevent SSRF."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) to {newurl!r} blocked",
            headers,
            fp,
        )


def _parse_content_length(headers) -> Optional[int]:
    """Parse non-negative Content-Length header, raising CorruptBundleError if invalid."""
    if headers is None:
        return None
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise CorruptBundleError(f"Invalid Content-Length header: {raw!r}") from exc
    if value < 0:
        raise CorruptBundleError(f"Negative Content-Length header: {value}")
    return value


class RemoteBundleStore:
    """Downloads and verifies Triton cache bundles from file:// mirrors or HTTP(S) stores."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 10.0,
        max_retries: int = 2,
        failure_threshold: int = 3,
        reset_timeout_s: float = 30.0,
        max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> None:
        if not base_url or not isinstance(base_url, str):
            raise ValueError("base_url must be a non-empty string.")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if max_manifest_bytes <= 0:
            raise ValueError("max_manifest_bytes must be > 0.")
        if max_artifact_bytes <= 0:
            raise ValueError("max_artifact_bytes must be > 0.")

        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.max_manifest_bytes = int(max_manifest_bytes)
        self.max_artifact_bytes = int(max_artifact_bytes)
        self._file_root = _parse_file_base(self.base_url)
        self._opener = urllib.request.build_opener(_RejectRedirectsHandler)
        self._breaker = _CircuitBreaker(
            failure_threshold=failure_threshold,
            reset_timeout_s=reset_timeout_s,
        )

    @property
    def circuit_open(self) -> bool:
        """Return True when the failure-threshold circuit breaker is open."""
        return self._breaker.is_open

    def _build_http_url(self, *parts: str) -> str:
        encoded = "/".join(urllib.parse.quote(part, safe="") for part in parts)
        return f"{self.base_url}/{encoded}"

    def _read_bytes_once(self, *parts: str, max_bytes: Optional[int] = None) -> bytes:
        limit = self.max_manifest_bytes if max_bytes is None else max_bytes
        if self._file_root is not None:
            root_resolved = self._file_root.resolve()
            src_path = self._file_root.joinpath(*parts).resolve()
            if not src_path.is_relative_to(root_resolved):
                raise CorruptBundleError(f"Remote file path escapes root: {parts!r}")
            if not src_path.is_file():
                raise _RemoteNotFound(f"Remote file not found: {src_path}")
            size = src_path.stat().st_size
            if size > limit:
                raise CorruptBundleError(
                    f"Remote manifest size {size} exceeds max_manifest_bytes ({limit})"
                )
            return src_path.read_bytes()

        url = self._build_http_url(*parts)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "triton-cache-loader/0.1.0"},
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                content_length = _parse_content_length(resp.headers)
                if content_length is not None and content_length > limit:
                    raise CorruptBundleError(
                        f"Remote manifest Content-Length {content_length} exceeds max_manifest_bytes ({limit})"
                    )
                buf = bytearray()
                while True:
                    chunk = resp.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    if len(buf) + len(chunk) > limit:
                        raise CorruptBundleError(
                            f"Remote manifest stream exceeds max_manifest_bytes ({limit})"
                        )
                    buf.extend(chunk)
                if content_length is not None and len(buf) != content_length:
                    raise CorruptBundleError(
                        f"Truncated remote manifest: expected {content_length} bytes, got {len(buf)}"
                    )
                return bytes(buf)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise _RemoteNotFound(f"Remote resource not found (404): {url}") from exc
            raise

    def _copy_to_file_once(
        self,
        dest_path: Path,
        *parts: str,
        expected_size: Optional[int] = None,
    ) -> None:
        cap = self.max_artifact_bytes
        if expected_size is not None:
            if expected_size < 0 or expected_size > self.max_artifact_bytes:
                raise CorruptBundleError(
                    f"Declared artifact size {expected_size} exceeds limit {self.max_artifact_bytes}"
                )
            cap = expected_size

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if self._file_root is not None:
            root_resolved = self._file_root.resolve()
            src_path = self._file_root.joinpath(*parts).resolve()
            if not src_path.is_relative_to(root_resolved):
                raise CorruptBundleError(f"Remote artifact path escapes root: {parts!r}")
            if not src_path.is_file():
                raise _RemoteNotFound(f"Remote file not found: {src_path}")
            actual_size = src_path.stat().st_size
            if actual_size > cap or (expected_size is not None and actual_size != expected_size):
                raise CorruptBundleError(
                    f"Remote file artifact size mismatch: expected {expected_size}, got {actual_size}"
                )
            shutil.copyfile(src_path, dest_path)
            return

        url = self._build_http_url(*parts)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "triton-cache-loader/0.1.0"},
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                content_length = _parse_content_length(resp.headers)
                if content_length is not None:
                    if content_length > self.max_artifact_bytes:
                        raise CorruptBundleError(
                            f"Remote artifact Content-Length {content_length} exceeds max_artifact_bytes ({self.max_artifact_bytes})"
                        )
                    if expected_size is not None and content_length != expected_size:
                        raise CorruptBundleError(
                            f"Remote artifact Content-Length {content_length} != declared {expected_size}"
                        )

                bytes_read = 0
                with dest_path.open("wb") as handle:
                    while True:
                        chunk = resp.read(_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        bytes_read += len(chunk)
                        if bytes_read > cap:
                            raise CorruptBundleError(
                                f"Remote artifact stream exceeds byte cap ({cap})"
                            )
                        handle.write(chunk)

                if content_length is not None and bytes_read != content_length:
                    raise CorruptBundleError(
                        f"Truncated artifact download: expected {content_length} bytes, got {bytes_read}"
                    )
                if expected_size is not None and bytes_read != expected_size:
                    raise CorruptBundleError(
                        f"Artifact size mismatch: declared {expected_size} bytes, got {bytes_read}"
                    )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise _RemoteNotFound(f"Remote resource not found (404): {url}") from exc
            raise

    def _execute_with_retry(self, op):
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return op()
            except _RemoteNotFound:
                raise
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_exc = exc

            if attempt < self.max_retries:
                time.sleep(min(0.1 * (2**attempt), 1.0))

        self._breaker.record_failure()
        raise RemoteFetchError(
            f"Failed fetching from remote store {self.base_url}: {last_exc}"
        ) from last_exc

    def fetch_bundle(
        self,
        arch_id: str,
        dest_store: LocalBundleStore,
        verify_checksums: bool = True,
    ) -> BundleManifest:
        """Download a bundle into staging, verify SHA-256 digests, and commit atomically."""
        validated_id = _validate_arch_id(arch_id)
        if not self._breaker.allow_request():
            raise CircuitBreakerOpenError(
                f"Remote store circuit breaker is open for {self.base_url}"
            )

        try:
            try:
                manifest_bytes = self._execute_with_retry(
                    lambda: self._read_bytes_once(
                        validated_id, "manifest.json", max_bytes=self.max_manifest_bytes
                    )
                )
            except _RemoteNotFound as exc:
                self._breaker.record_success()
                raise BundleNotFoundError(
                    f"No remote bundle found for arch_id={validated_id} at {self.base_url}"
                ) from exc

            try:
                manifest_text = manifest_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CorruptBundleError(
                    f"Remote manifest for {validated_id} is not valid UTF-8: {exc}"
                ) from exc

            manifest = BundleManifest.from_json(manifest_text)
            if manifest.arch.arch_id != validated_id:
                raise CorruptBundleError(
                    f"Remote manifest arch_id {manifest.arch.arch_id!r} does not match {validated_id!r}"
                )

            dest_store.store_dir.mkdir(parents=True, exist_ok=True)
            staging_dir = Path(
                tempfile.mkdtemp(prefix=f".remote-staging-{validated_id}-", dir=dest_store.store_dir)
            )
            staging_artifacts = staging_dir / "artifacts"
            staging_artifacts.mkdir(parents=True, exist_ok=True)

            try:
                manifest.save(staging_dir / "manifest.json")
                for entry in manifest.artifacts:
                    rel_parts = PurePosixPath(entry.relative_path).parts
                    dest_file = staging_artifacts.joinpath(*rel_parts)
                    try:
                        self._execute_with_retry(
                            lambda parts=rel_parts, dst=dest_file, exp=entry.size_bytes: self._copy_to_file_once(
                                dst, validated_id, "artifacts", *parts, expected_size=exp
                            )
                        )
                    except _RemoteNotFound as exc:
                        raise CorruptBundleError(
                            f"Remote bundle {validated_id} missing listed artifact {entry.relative_path}"
                        ) from exc

                if verify_checksums:
                    verify_artifacts(staging_artifacts, manifest)

                committed = dest_store.commit_staged_bundle(validated_id, staging_dir, overwrite=True)
                self._breaker.record_success()
                return committed
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
        except CorruptBundleError:
            self._breaker.record_failure()
            raise
