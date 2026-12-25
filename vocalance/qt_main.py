from __future__ import annotations

import os

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.pop("SSLKEYLOGFILE", None)

import asyncio
import contextlib
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from vocalance.app.services.command_flow.management.protected_terms_validator import ProtectedTermsValidator

from PySide6.QtWidgets import QApplication

from vocalance.app.config.app_config import AppInfoConfig, GlobalAppConfig
from vocalance.app.config.logging_config import setup_logging
from vocalance.app.event_bus import EventBus
from vocalance.app.lifecycle.lifecycle import AppLifecycle
from vocalance.app.lifecycle.registry import ServiceSpec, build_services, register_services_for_teardown
from vocalance.app.ui.qt_startup_window import StartupProgressTracker, StartupWindow
from vocalance.app.ui.qt_theme import theme
from vocalance.app.ui.utils.window_icon_manager import WindowIconManager

logger = logging.getLogger(__name__)


def build_validator(c: Dict[str, Any]) -> ProtectedTermsValidator:
    from vocalance.app.services.command_flow.management.protected_terms_validator import ProtectedTermsValidator

    validator = ProtectedTermsValidator(config=c["config"], storage=c["storage"])
    validator.setup_invalidation_subscriptions(c["event_bus"])
    return validator


def service_specs() -> List[ServiceSpec]:
    """Declare every service in construction order.

    Teardown is the reverse of this order (LIFO), so adding a new service is a
    single-line edit: construction, registration, and teardown are all derived
    from this list. Heavy module imports stay scoped to this function so they
    only fire when ``construct_services`` runs (on a worker thread), not on
    ``qt_main`` import and not on the GUI thread.
    """
    from vocalance.app.services.activity_tracker import ActivityTracker
    from vocalance.app.services.capture.audio_capture_service import AudioCaptureService
    from vocalance.app.services.command_flow.execution.automation_service import AutomationService
    from vocalance.app.services.command_flow.execution.grid.click_tracker_service import ClickTrackerService
    from vocalance.app.services.command_flow.execution.grid.grid_service import GridService
    from vocalance.app.services.command_flow.execution.mark_service import MarkService
    from vocalance.app.services.command_flow.management.command_management_service import CommandManagementService
    from vocalance.app.services.command_flow.parsing.parser import CentralizedCommandParser
    from vocalance.app.services.command_flow.pause_state_manager import PauseStateManager
    from vocalance.app.services.command_flow.segmenting.command_segmenter_service import CommandSegmenterService
    from vocalance.app.services.command_flow.segmenting.sound_segmenter_service import SoundSegmenterService
    from vocalance.app.services.command_flow.sound_recognition.sound_service import SoundService
    from vocalance.app.services.command_flow.speech_recognition.command_speech_service import CommandSpeechService
    from vocalance.app.services.dictation_flow.dictation_coordinator import DictationCoordinator
    from vocalance.app.services.keyboard_input_service import KeyboardInputService
    from vocalance.app.services.storage.runtime_configuration import RuntimeConfigurationStore
    from vocalance.app.services.storage.storage_service import StorageService

    return [
        ServiceSpec(
            name="activity_tracker",
            factory=lambda c: ActivityTracker(
                config=c["config"].activity_tracking,
                activity_logs_dir=c["config"].storage.activity_logs_dir,
            ),
        ),
        ServiceSpec(name="input_service", factory=lambda c: KeyboardInputService(event_bus=c["event_bus"])),
        ServiceSpec(name="storage", factory=lambda c: StorageService(config=c["config"])),
        ServiceSpec(
            name="runtime_config",
            factory=lambda c: RuntimeConfigurationStore(event_bus=c["event_bus"], config=c["config"], storage=c["storage"]),
        ),
        ServiceSpec(name="validator", factory=build_validator),
        ServiceSpec(name="grid", factory=lambda c: GridService(event_bus=c["event_bus"], config=c["config"])),
        ServiceSpec(
            name="automation",
            factory=lambda c: AutomationService(
                event_bus=c["event_bus"],
                config=c["config"],
                input_service=c["input_service"],
                activity_tracker=c["activity_tracker"],
            ),
        ),
        ServiceSpec(
            name="click_tracker",
            factory=lambda c: ClickTrackerService(
                event_bus=c["event_bus"],
                storage=c["storage"],
                gui_event_loop=c["gui_loop"],
                lifecycle=c["lifecycle"],
                ui_refresh_debounce_s=c["config"].grid.click_history_ui_refresh_debounce_s,
                persist_debounce_s=c["config"].grid.click_history_persist_debounce_s,
            ),
        ),
        ServiceSpec(
            name="mark",
            factory=lambda c: MarkService(
                event_bus=c["event_bus"],
                config=c["config"],
                storage=c["storage"],
                protected_terms_validator=c["validator"],
                input_service=c["input_service"],
            ),
        ),
        ServiceSpec(
            name="command_management",
            factory=lambda c: CommandManagementService(
                event_bus=c["event_bus"], storage=c["storage"], protected_terms_validator=c["validator"]
            ),
        ),
        ServiceSpec(name="pause_state_manager", factory=lambda c: PauseStateManager(event_bus=c["event_bus"])),
        ServiceSpec(
            name="centralized_parser",
            factory=lambda c: CentralizedCommandParser(
                event_bus=c["event_bus"],
                app_config=c["config"],
                storage=c["storage"],
                pause_state_manager=c["pause_state_manager"],
            ),
        ),
        ServiceSpec(
            name="command_speech",
            factory=lambda c: CommandSpeechService(
                event_bus=c["event_bus"],
                config=c["config"],
                storage=c["storage"],
            ),
        ),
        ServiceSpec(
            name="audio_capture",
            factory=lambda c: AudioCaptureService(event_bus=c["event_bus"], config=c["config"], main_event_loop=c["gui_loop"]),
        ),
        ServiceSpec(
            name="command_segmenter",
            factory=lambda c: CommandSegmenterService(event_bus=c["event_bus"], config=c["config"]),
        ),
        ServiceSpec(
            name="sound_segmenter",
            factory=lambda c: SoundSegmenterService(event_bus=c["event_bus"], config=c["config"]),
        ),
        ServiceSpec(
            name="dictation",
            factory=lambda c: DictationCoordinator(
                event_bus=c["event_bus"],
                config=c["config"],
                storage=c["storage"],
                gui_event_loop=c["gui_loop"],
                input_service=c["input_service"],
                lifecycle=c["lifecycle"],
                activity_tracker=c["activity_tracker"],
                cancel_token=c["cancel_token"],
            ),
        ),
        ServiceSpec(
            name="sound_service",
            factory=lambda c: SoundService(event_bus=c["event_bus"], config=c["config"], storage=c["storage"]),
        ),
    ]


def construct_services(ctx: Dict[str, Any]) -> List[ServiceSpec]:
    """Resolve heavy service module imports and run synchronous constructors.

    Invoked through ``lifecycle.run_blocking`` so the GUI thread is free to keep
    painting the startup window while the worker thread imports tensorflow,
    vosk, llama_cpp, sherpa_onnx, and constructs every service. Service factories
    only touch event-bus subscriptions and plain Python state in ``__init__``,
    none of which require a running asyncio loop or the GUI thread.
    """
    specs = service_specs()
    build_services(specs, ctx)
    return specs


def xasr_assets_ready() -> bool:
    """Return True if the X-ASR model files are all present in the expected location."""
    asr_dir = Path(__file__).parent / "app" / "assets" / "asr" / "chunk-480ms-model"
    required = ["encoder-480ms.onnx", "decoder-480ms.onnx", "joiner-480ms.onnx", "tokens.txt"]
    return all((asr_dir / f).is_file() for f in required)


def validate_critical_assets(config: GlobalAppConfig) -> bool:
    """Return False if required on-disk assets (e.g. Vosk) are missing."""
    vosk_path = config.asset_paths.get_vosk_model_path()
    if not os.path.exists(vosk_path):
        logger.critical(
            "Vosk model not found: %s - download from https://alphacephei.com/vosk/models",
            vosk_path,
        )
        return False
    return True


async def run_initialization(
    services: SimpleNamespace,
    config: GlobalAppConfig,
    lifecycle: AppLifecycle,
    progress: StartupProgressTracker,
) -> None:
    """Run the staged async initialization for already-constructed services."""
    progress.start_step(step_name="Initializing storage...")
    progress.update_status_animated(status="Loading user settings")
    await services.runtime_config.initialize()
    progress.update_status_animated(status="Initializing click tracking")
    await services.click_tracker.initialize()
    await services.centralized_parser.initialize()
    progress.complete_step()

    progress.start_step(step_name="Starting audio processing...")

    yamnet_path = os.path.join(config.storage.sound_model_dir, "yamnet")
    yamnet_ready = (
        os.path.exists(yamnet_path)
        and os.path.exists(os.path.join(yamnet_path, "saved_model.pb"))
        and os.path.exists(os.path.join(yamnet_path, "variables"))
    )
    progress.update_status_animated(
        status=(
            "Initializing sound recognition"
            if yamnet_ready
            else "Loading YAMNet model. This should take 1-2 minutes on first use."
        )
    )
    await services.sound_service.initialize()
    lifecycle.spawn(
        lifecycle.run_blocking(services.sound_service.recognizer.warm_start_esc50_samples, name="esc50-warmup"),
        name="esc50-warmup",
    )

    progress.update_status_animated(status="Initializing command speech recognition")
    await services.command_speech.initialize()

    progress.update_sub_step(sub_step_name="Preparing dictation system...")

    from vocalance.app.services.dictation_flow.speech_recognition.asr_model_downloader import ASRModelDownloader

    try:
        asr_downloader = ASRModelDownloader(config)
    except RuntimeError:
        logger.exception("Cannot resolve assets root; speech model download is not possible")
        asr_downloader = None

    if asr_downloader is not None and not xasr_assets_ready():
        logger.info("X-ASR model files not found — downloading from Hugging Face")
        progress.update_sub_step(
            sub_step_name="Downloading speech-to-text model. First launch may take a few minutes.",
            progress=0.25,
        )
        try:
            asr_ready = await asr_downloader.download(
                cancel_event=lifecycle.cancel_token.threading_event(),
                progress_cb=lambda msg: progress.update_sub_step(sub_step_name=msg, progress=0.35),
            )
        except Exception as exc:
            raise RuntimeError(f"Speech-to-text model download failed: {exc}") from exc
        if not asr_ready:
            raise asyncio.CancelledError()
        logger.info("X-ASR model download complete")

    if asr_downloader is None:
        logger.error("Hotword tokenizer download skipped: assets root is unavailable")
    else:
        model_path = asr_downloader.bpe_model_path()
        vocab_path = asr_downloader.bpe_vocab_path()
        logger.info(
            "Hotword tokenizer check: model=%s exists=%s vocab=%s exists=%s",
            model_path,
            model_path.is_file(),
            vocab_path,
            vocab_path.is_file(),
        )
        if asr_downloader.bpe_ready():
            logger.info("Hotword tokenizer already on disk; skipping download")
        else:
            logger.info("Hotword tokenizer not found — downloading SentencePiece model")
            progress.update_sub_step(sub_step_name="Downloading hotword tokenizer.", progress=0.45)
            try:
                bpe_ready = await asr_downloader.download_bpe_vocab(
                    cancel_event=lifecycle.cancel_token.threading_event(),
                    progress_cb=lambda msg: progress.update_sub_step(sub_step_name=msg, progress=0.5),
                )
            except Exception:
                logger.exception("Hotword tokenizer download failed; dictation will run without hotwords")
            else:
                logger.info(
                    "Hotword tokenizer download finished: ready=%s model_exists=%s vocab_exists=%s",
                    bpe_ready,
                    model_path.is_file(),
                    vocab_path.is_file(),
                )

    from vocalance.app.utils.llm_dep_check import llm_deps_available

    if llm_deps_available() and not config.llm.uses_local_endpoint():
        allow = config.local_llm_allowlist
        spec = allow.artifact_for(config.llm.selected_model_id) or allow.artifact_for(allow.default_id)
        if spec is not None:
            from vocalance.app.services.dictation_flow.llm.llm_model_downloader import IntegrityError, LLMModelDownloader

            downloader = LLMModelDownloader(config)
            if not downloader.model_bundle_complete(spec.gguf_filenames):
                logger.info(
                    "LLM model bundle not found on disk — downloading: id=%r repo=%r files=%s",
                    spec.id,
                    spec.repo_id,
                    list(spec.gguf_filenames),
                )
                progress.update_sub_step(
                    sub_step_name="Fetching AI Model. First launch may take several minutes.",
                    progress=0.55,
                )
                try:
                    downloaded_path = await downloader.download_model_bundle(
                        repo_id=spec.repo_id,
                        filenames=list(spec.gguf_filenames),
                        cancel_event=lifecycle.cancel_token.threading_event(),
                    )
                except IntegrityError as exc:
                    raise RuntimeError(f"LLM model failed integrity check: {exc}") from exc
                if not downloaded_path:
                    logger.error(
                        "LLM model download returned no path: id=%r repo=%r files=%s",
                        spec.id,
                        spec.repo_id,
                        list(spec.gguf_filenames),
                    )
                    raise RuntimeError("Critical asset download failed: LLM model")
                logger.info("LLM model bundle ready: %s", downloaded_path)

    progress.update_sub_step(
        sub_step_name=(
            "Initializing dictation"
            if xasr_assets_ready()
            else "X-ASR model assets missing — check vocalance/app/assets/asr/chunk-480ms-model/"
        ),
        progress=0.75,
    )
    if not await services.dictation.initialize():
        raise RuntimeError("Critical dictation initialization failed")

    progress.complete_step()


async def show_terminal_message(startup_window: Optional[StartupWindow], message: str, hold_s: float) -> None:
    """Display a terminal message on the startup window briefly before tearing down."""
    if startup_window is not None:
        with contextlib.suppress(RuntimeError):
            startup_window.update_progress(0.0, message, animate=False)
    await asyncio.sleep(hold_s)


async def main() -> None:
    """Configure the runtime, run startup, await shutdown, then tear everything down."""
    logging.getLogger("numba").setLevel(logging.WARNING)

    qt_app = QApplication.instance()
    if qt_app is None:
        raise RuntimeError("QApplication instance is missing; create it before calling main()")

    lifecycle = AppLifecycle()
    lifecycle.install_signal_handlers()

    startup_window: Optional[StartupWindow] = None

    try:
        config = GlobalAppConfig()
        AppInfoConfig()
        setup_logging(config=config.logging)
        os.makedirs(config.storage.user_data_root, exist_ok=True)
        logger.info("Vocalance starting")

        qt_app.setQuitOnLastWindowClosed(False)

        icon_path = Path(config.asset_paths.icon_path) if config.asset_paths.icon_path else None
        icon_manager = WindowIconManager(icon_path=icon_path)
        if icon_manager.load_icon():
            icon_manager.apply_to_application(qt_app)
        else:
            logger.warning("Failed to load application icon")

        theme.load_fonts(config.asset_paths.fonts_dir)
        theme.load_stylesheet()
        theme.apply_stylesheet(qt_app)
        qt_app.setFont(theme.get_font(size="medium", weight="regular"))

        startup_window = StartupWindow(
            logger=logging.getLogger("StartupWindow"),
            asset_paths_config=config.asset_paths,
            lifecycle=lifecycle,
            icon_manager=icon_manager,
        )
        startup_window.show()
        qt_app.processEvents()

        if not validate_critical_assets(config):
            await show_terminal_message(startup_window, "Critical assets missing. Please check logs.", 3.0)
            return

        event_bus = EventBus()
        gui_loop = asyncio.get_running_loop()

        progress = StartupProgressTracker(startup_window=startup_window, total_steps=3)
        progress.start_step(step_name="Loading core components...")
        progress.update_status_animated(status="Initializing services")

        ctx: Dict[str, Any] = {
            "event_bus": event_bus,
            "config": config,
            "gui_loop": gui_loop,
            "cancel_token": lifecycle.cancel_token,
            "lifecycle": lifecycle,
        }
        specs = await lifecycle.run_blocking(construct_services, ctx, name="services-build")
        services = SimpleNamespace(**{spec.name: ctx[spec.name] for spec in specs})

        lifecycle.register_resource(event_bus)
        register_services_for_teardown(specs, ctx, lifecycle)
        progress.complete_step()

        event_bus.start(gui_loop)

        init_task = asyncio.create_task(
            run_initialization(services, config, lifecycle, progress),
            name="initialize-services",
        )
        lifecycle.register_init_task(init_task)
        if lifecycle.is_shutdown_requested():
            init_task.cancel()
        try:
            await init_task
        except asyncio.CancelledError:
            logger.info("Initialization cancelled")
            await show_terminal_message(startup_window, "Startup cancelled by user", 1.0)
            return
        except RuntimeError as exc:
            logger.critical("Critical initialization error: %s", exc)
            await show_terminal_message(
                startup_window,
                "Initialization failed. Please check your internet connection and try again.",
                3.0,
            )
            return
        finally:
            lifecycle.clear_init_task()

        services.audio_capture.start()
        startup_window.update_progress(1.0, "Ready!", animate=False)
        await asyncio.sleep(0.5)

        from vocalance.app.ui.qt_main_window import VocalanceMainWindow

        main_window = VocalanceMainWindow(
            event_bus=event_bus,
            logger=logging.getLogger("MainWindow"),
            config=config,
            input_service=services.input_service,
            icon_manager=icon_manager,
            lifecycle=lifecycle,
        )
        lifecycle.register_resource(main_window)
        await services.click_tracker.publish_click_history_snapshot()
        main_window.show()
        main_window.raise_()
        main_window.activateWindow()
        startup_window.close_after_initialization()

        logger.info("Application running")
        await lifecycle.wait()
        logger.info("Shutdown signal received")

    except Exception:
        logger.exception("Unhandled error during application lifecycle")
    finally:
        if startup_window is not None:
            with contextlib.suppress(RuntimeError):
                startup_window.close()
        await lifecycle.teardown()
        with contextlib.suppress(Exception):
            qt_app.quit()
        logger.info("Application shutdown complete")
