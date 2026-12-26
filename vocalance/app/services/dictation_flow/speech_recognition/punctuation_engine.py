from __future__ import annotations

import hashlib
import logging
import pathlib
import re
import shutil
import tarfile
import threading
import time
from typing import TYPE_CHECKING, Callable, Optional
from urllib.parse import urlparse

import httpx

from vocalance.app.config.app_config import GlobalAppConfig, punctuation_model_artifact
from vocalance.app.lifecycle.worker import run_blocking
from vocalance.app.services.dictation_flow.speech_recognition.asr_model_downloader import (
    CHUNK_BYTES,
    IntegrityError,
    host_is_trusted,
    sha256_of_file,
)

if TYPE_CHECKING:
    import sherpa_onnx

logger = logging.getLogger(__name__)

TRUSTED_GITHUB_HOSTS = frozenset(
    {
        "github.com",
        "raw.githubusercontent.com",
        "objects.githubusercontent.com",
        "codeload.github.com",
        "release-assets.githubusercontent.com",
    }
)
_CLAUSE_PUNCT_RE = re.compile(r'[.,;:!?"]+')


def _validate_github_redirect(response: httpx.Response) -> None:
    if not response.is_redirect:
        return
    host = urlparse(response.headers.get("location", "")).hostname or ""
    if host and not host_is_trusted(host, TRUSTED_GITHUB_HOSTS):
        raise ValueError(f"Blocked redirect to untrusted host: {host!r}")


def default_punctuation_model_dir(config: GlobalAppConfig) -> pathlib.Path:
    artifact = punctuation_model_artifact()
    assets_root = config.asset_paths.assets_root
    if assets_root is not None:
        return assets_root / "asr" / artifact.local_folder_name
    return pathlib.Path(__file__).parent.parent.parent.parent / "assets" / "asr" / artifact.local_folder_name


def punctuation_assets_ready(config: GlobalAppConfig) -> bool:
    artifact = punctuation_model_artifact()
    model_dir = default_punctuation_model_dir(config)
    return (model_dir / artifact.model_filename).is_file() and (model_dir / artifact.vocab_filename).is_file()


def _sync_download_punctuation_model(
    config: GlobalAppConfig,
    cancel_event: Optional[threading.Event],
    progress_cb: Optional[Callable[[str], None]],
) -> pathlib.Path:
    artifact = punctuation_model_artifact()
    model_dir = default_punctuation_model_dir(config)
    asr_dir = model_dir.parent
    temp_dir = asr_dir / "_punct_download_temp"
    archive_path = temp_dir / "punct.tar.bz2"

    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Download cancelled: punctuation model")
        if progress_cb:
            progress_cb("Downloading punctuation model...")
        host = urlparse(artifact.url).hostname or ""
        if not host_is_trusted(host, TRUSTED_GITHUB_HOSTS):
            raise ValueError(f"Blocked download from untrusted host: {host!r}")
        with httpx.Client(
            timeout=httpx.Timeout(300.0, connect=60.0),
            follow_redirects=True,
            event_hooks={"response": [_validate_github_redirect]},
        ) as client:
            with client.stream("GET", artifact.url) as response:
                response.raise_for_status()
                hasher = hashlib.sha256()
                with open(archive_path, "wb") as out:
                    for chunk in response.iter_bytes(chunk_size=CHUNK_BYTES):
                        if cancel_event and cancel_event.is_set():
                            raise RuntimeError("Download cancelled: punctuation model")
                        if chunk:
                            out.write(chunk)
                            hasher.update(chunk)

        actual = hasher.hexdigest()
        if actual != artifact.sha256.lower():
            # Double-check from disk in case stream chunking was interrupted.
            actual = sha256_of_file(archive_path)
            if actual != artifact.sha256.lower():
                raise IntegrityError(f"SHA-256 mismatch for punctuation model: expected {artifact.sha256} got {actual}")

        extract_root = temp_dir / "extract"
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, mode="r:bz2") as tf:
            tf.extractall(extract_root, filter="data")

        extracted_dir = extract_root / artifact.local_folder_name
        if not (extracted_dir / artifact.model_filename).is_file() or not (extracted_dir / artifact.vocab_filename).is_file():
            raise RuntimeError("Punctuation model archive missing expected files")

        if model_dir.exists():
            shutil.rmtree(model_dir)
        shutil.move(str(extracted_dir), str(model_dir))
        logger.info("Punctuation model ready: %s", model_dir)
        return model_dir
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


async def download_punctuation_model(
    config: GlobalAppConfig,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> bool:
    """Download and verify the official sherpa-onnx English punctuation/casing model."""
    try:
        await run_blocking(
            _sync_download_punctuation_model,
            config,
            cancel_event,
            progress_cb,
            name="punct-download",
        )
    except RuntimeError as exc:
        if "cancelled" in str(exc).lower():
            return False
        raise
    return punctuation_assets_ready(config)


def strip_clause_punctuation(text: str) -> str:
    """Remove sentence/clause punctuation and lowercase while keeping symbols like ``%``, ``/``, ``-``, and ``'``."""
    if not text:
        return ""
    cleaned = _CLAUSE_PUNCT_RE.sub(" ", text).lower()
    return re.sub(r"\s+", " ", cleaned).strip()


class PunctuationEngine:
    """Text-only English punctuation & truecasing model (``sherpa_onnx.OnlinePunctuation``).

    Operates purely on words (never audio silence duration), so long pauses mid-thought
    cannot insert spurious sentence breaks.
    """

    def __init__(self, config: GlobalAppConfig, model_dir: Optional[pathlib.Path] = None) -> None:
        self.config = config
        self.model_dir = model_dir if model_dir is not None else default_punctuation_model_dir(config)
        self._punct: Optional[sherpa_onnx.OnlinePunctuation] = None
        self._lock = threading.Lock()
        self.load()

    def load(self) -> None:
        import sherpa_onnx

        artifact = punctuation_model_artifact()
        model_path = self.model_dir / artifact.model_filename
        vocab_path = self.model_dir / artifact.vocab_filename
        t0 = time.monotonic()
        cfg = sherpa_onnx.OnlinePunctuationConfig(
            model_config=sherpa_onnx.OnlinePunctuationModelConfig(
                cnn_bilstm=str(model_path),
                bpe_vocab=str(vocab_path),
                num_threads=2,
                provider="cpu",
            )
        )
        self._punct = sherpa_onnx.OnlinePunctuation(cfg)
        logger.info("PunctuationEngine loaded from %s in %.2fs", self.model_dir, time.monotonic() - t0)

    def punctuate(self, text: str) -> str:
        """Strip acoustic punctuation, lowercase, and re-punctuate purely from text."""
        raw_words = strip_clause_punctuation(text)
        if not raw_words:
            return ""
        with self._lock:
            if self._punct is None:
                return text
            return str(self._punct.add_punctuation_with_case(raw_words)).strip()

    async def shutdown(self) -> None:
        with self._lock:
            self._punct = None
        logger.info("PunctuationEngine shut down")
