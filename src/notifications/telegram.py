"""
Telegram notification module for remote experiment monitoring.

Why this module exists:
    Training experiments run for hours on a remote machine. Without notifications,
    it is necessary to check manually via SSH. With the bot, the result arrives on
    the phone as soon as training finishes, or if it fails.

Configuration (via .env at the project root, never commit it):
    TELEGRAM_BOT_TOKEN=<BotFather token>
    TELEGRAM_CHAT_ID=<chat id>

Direct usage:
    from src.notifications.telegram import TelegramNotifier
    notifier = TelegramNotifier.from_env()
    notifier.send_start(experiment_name, cfg)
    notifier.send_success(experiment_name, metrics)
    notifier.send_failure(experiment_name, error)

Behavior on network failure:
    All functions are silent on error: a Telegram network problem must NEVER
    interrupt training. The error is only logged.
"""

import logging
import os
import socket
import sys
import traceback
from datetime import datetime
from pathlib import Path

import requests

# Current machine hostname: appears in all messages to identify which machine
# the notification came from when running on multiple servers
_HOSTNAME = socket.gethostname()

log = logging.getLogger(__name__)

# Base URL of the Telegram API.
_TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
_TELEGRAM_DOC_API = "https://api.telegram.org/bot{token}/sendDocument"


def _make_log_path(label: str) -> Path:
    """
    Return the default path of a log file for a given label.

    Format: logs/{label}_{YYYYMMDD_HHMMSS}.log
    The logs/ directory is at the project root (3 levels above this file).
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = label.replace("/", "_").replace(" ", "_")
    logs_dir = Path(__file__).resolve().parents[2] / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir / f"{safe_label}_{ts}.log"


class _Tee:
    """Write simultaneously to multiple streams; used for tee of stdout/stderr."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> None:
        for s in self.streams:
            s.write(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()

    def isatty(self) -> bool:
        return False


class LogCapture:
    """
    Context manager that records stdout/stderr to a log file (tee).

    On exception, sends the log file to Telegram via send_document().
    The file is always written regardless of success or failure.

    Usage:
        log_path = _make_log_path("copy_paste_bccd_cp_log")
        with LogCapture(log_path, notifier, label="copy-paste bccd_cp_log"):
            generate_dataset(...)

    Why tee (not pure redirect):
        Keeping the output visible in the terminal during execution is important
        for interactive debugging. The file accumulates everything silently in
        parallel.
    """

    def __init__(
        self,
        log_path: "Path",
        notifier: "TelegramNotifier",
        label: str = "",
    ) -> None:
        self.log_path = Path(log_path)
        self.notifier = notifier
        self.label = label
        self._orig_stdout = None
        self._orig_stderr = None
        self._log_file = None

    def __enter__(self) -> "LogCapture":
        import tempfile

        # Try to open the log at the requested path; if it fails due to
        # permissions, use a temporary file in /tmp to avoid blocking the pipeline.
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("w", encoding="utf-8")
        except (PermissionError, OSError) as exc:
            fallback = Path(tempfile.mktemp(
                suffix=".log",
                prefix=f"{self.log_path.stem}_",
            ))
            log.warning(
                f"LogCapture: could not create {self.log_path} ({exc}). "
                f"Using fallback: {fallback}"
            )
            self.log_path = fallback
            self._log_file = self.log_path.open("w", encoding="utf-8")

        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = _Tee(self._orig_stdout, self._log_file)
        sys.stderr = _Tee(self._orig_stderr, self._log_file)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore streams before sending (avoids writing to a closed file)
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        try:
            self._log_file.flush()
            self._log_file.close()
        except Exception:
            pass

        if exc_type is not None:
            caption = "❌ <b>Error log</b>"
            if self.label:
                caption += f" - {self.label}"
            try:
                self.notifier.send_document(self.log_path, caption=caption)
            except Exception:
                pass

        return False  # does not suppress the exception


def _load_env() -> None:
    """
    Load variables from the .env file at the project root into os.environ.

    Why not use python-dotenv:
        Avoids an extra dependency. Manual reading is enough for the simple
        KEY=VALUE format we use. Commented lines (#) are ignored.

    Does not overwrite variables already defined in the environment: this lets
    system environment variables (e.g. in CI/CD) take precedence over the .env.
    """
    # Locate the .env relative to the project root (two levels above this file)
    env_path = Path(__file__).parent.parent.parent / ".env"

    if not env_path.exists():
        return  # .env is optional; in production the vars come from the environment

    for line in env_path.read_text().splitlines():
        line = line.strip()

        # Ignore empty lines and comments
        if not line or line.startswith("#"):
            continue

        # Parse KEY=VALUE (only the first occurrence of =)
        if "=" not in line:
            continue

        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()

        # Do not overwrite vars already defined in the system environment
        if key not in os.environ:
            os.environ[key] = value


class TelegramNotifier:
    """
    Send formatted messages to a Telegram chat via the Bot API.

    Each public method corresponds to a training pipeline event:
        send_start()   - experiment started
        send_success() - training finished with metrics
        send_failure() - training failed with error details
        send_message() - free-form message (for advanced use)

    All calls are synchronous and silent on network error; they never interrupt
    the main training flow.
    """

    def __init__(self, token: str, chat_id: str) -> None:
        """
        Initialize the notifier with the bot credentials.

        Args:
            token   (str): bot token generated by BotFather
            chat_id (str): numeric ID of the destination chat
        """
        self.token = token
        self.chat_id = str(chat_id)
        self._api_url = _TELEGRAM_API.format(token=token)
        self._consecutive_failures = 0
        self._failure_alerted = False  # prevents spam of local alerts

    @classmethod
    def from_env(cls) -> "TelegramNotifier":
        """
        Create a TelegramNotifier reading credentials from .env or the environment.

        Returns:
            A configured TelegramNotifier, or an inert instance (NullNotifier)
            if the variables are not defined.

        Why return NullNotifier instead of raising an exception:
            Telegram is optional; if the credentials are not configured, training
            should not be interrupted. The NullNotifier absorbs all calls silently.
        """
        # Load .env before reading os.environ
        _load_env()

        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

        if not token or not chat_id:
            log.warning(
                "Telegram not configured (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing). "
                "Notifications disabled. Add the variables to .env to enable."
            )
            return _NullNotifier()  # type: ignore[return-value]

        log.info("Telegram configured; notifications active.")
        return cls(token, chat_id)

    def _redact(self, err: object) -> str:
        """Exception text without the bot token (requests puts the full URL, /bot<TOKEN>/, in the message)."""
        return str(err).replace(self.token, "<token>") if getattr(self, "token", "") else str(err)

    def send_message(self, text: str) -> bool:
        """
        Send a simple text message to the chat.

        Uses parse_mode=HTML to allow basic formatting (<b>, <code>, etc.)
        without needing to escape Markdown special characters.
        The machine hostname is automatically appended as a footer to all
        messages to identify the source when multiple machines are running
        experiments in parallel.

        Args:
            text (str): message in Telegram HTML format

        Returns:
            True if sent successfully, False if there was a network or API error
        """
        full_text = f"{text}\n<i>🖥️ {_HOSTNAME}</i>"
        try:
            response = requests.post(
                self._api_url,
                json={
                    "chat_id": self.chat_id,
                    "text": full_text,
                    "parse_mode": "HTML",
                    # Disable link previews: avoids artifact URLs generating large
                    # previews that clutter the chat
                    "disable_web_page_preview": True,
                },
                timeout=10,  # 10s is enough; more than that indicates a network problem
            )
            response.raise_for_status()
            self._consecutive_failures = 0
            self._failure_alerted = False
            return True

        except requests.exceptions.Timeout:
            log.warning("Telegram: timeout sending message (10s). Ignoring.")
            self._handle_send_failure()
            return False
        except requests.exceptions.RequestException as e:
            log.warning(f"Telegram: error sending message: {self._redact(e)}. Ignoring.")
            self._handle_send_failure()
            return False

    def _handle_send_failure(self) -> None:
        """
        Track consecutive failures and emit a local alert after 3 in a row.

        On a remote machine the user has no direct terminal visibility; after 3
        consecutive failures we print to the local stdout (captured by LogCapture)
        so the log indicates that notifications stopped working.
        """
        self._consecutive_failures += 1
        if self._consecutive_failures >= 3 and not self._failure_alerted:
            # Print directly to the original stdout to ensure it appears in the log
            print(
                f"\n[ALERT] Telegram disconnected - {self._consecutive_failures} consecutive "
                f"failures. Notifications are not being delivered to the phone.\n",
                flush=True,
            )
            self._failure_alerted = True

    def send_document(self, file_path: "Path", caption: str = "") -> bool:
        """
        Send a file to the chat via the Telegram sendDocument API.

        Useful for sending complete error logs without cluttering the chat with
        long text. If the file is larger than 45 MB (below Telegram's 50 MB
        limit), falls back to the last 100 lines as a text message.

        Args:
            file_path (Path): path of the file to send
            caption   (str):  HTML caption (appears below the file in the chat)

        Returns:
            True if sent successfully, False otherwise
        """
        file_path = Path(file_path)
        if not file_path.exists():
            log.warning(f"Telegram: file not found for sending: {file_path}")
            return False

        # Fallback to text if the file is > 45 MB
        if file_path.stat().st_size > 45 * 1024 * 1024:
            try:
                lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-100:])
                return self.send_message(
                    f"{caption}\n\n<b>(file too large - last 100 lines)</b>\n"
                    f"<pre>{tail[:3500]}</pre>"
                )
            except Exception as e:
                log.warning(f"Telegram: error in text fallback for large log: {self._redact(e)}")
                return False

        try:
            url = _TELEGRAM_DOC_API.format(token=self.token)
            with open(file_path, "rb") as f:
                response = requests.post(
                    url,
                    data={
                        "chat_id": self.chat_id,
                        "caption": caption,
                        "parse_mode": "HTML",
                    },
                    files={"document": (file_path.name, f, "text/plain")},
                    timeout=30,
                )
            response.raise_for_status()
            return True
        except requests.exceptions.Timeout:
            log.warning("Telegram: timeout sending document (30s). Ignoring.")
            return False
        except requests.exceptions.RequestException as e:
            log.warning(f"Telegram: error sending document: {self._redact(e)}. Ignoring.")
            return False

    def send_separator(self) -> None:
        """
        Send a separator message to visually mark the start of an execution.

        Must be called BEFORE send_start(): in run.py for individual runs and in
        batch_run.py for the start of the batch. Never between runs within a batch.
        """
        self.send_message("━━━━━━━━━━━━━━━━━━━━━━━━━━")

    def send_start(self, experiment: str, cfg: object) -> None:
        """
        Notify the start of an experiment with the main parameters.

        Args:
            experiment (str): experiment name (e.g. bccd_baseline_seed42)
            cfg: resolved Hydra configuration (OmegaConf DictConfig)
        """
        is_smoke = getattr(cfg, "smoke_test", False)
        smoke_tag = " <i>[SMOKE]</i>" if is_smoke else ""

        text = (
            f"🚀 <b>STARTING{smoke_tag}</b>\n"
            f"<code>{experiment}</code>\n"
            f"\n"
            f"📂 Dataset  : {cfg.dataset.name}\n"
            f"🔧 Technique: {cfg.technique.name}\n"
            f"🌱 Seed     : {cfg.seed}\n"
            f"⏱️ Epochs   : {3 if is_smoke else cfg.training.epochs}\n"
        )
        self.send_message(text)

    def send_success(self, experiment: str, metrics: dict) -> None:
        """
        Notify successful completion with the final metrics and their descriptions.

        Args:
            experiment (str): experiment name
            metrics   (dict): dict returned by run_training() with mAP50, f1, etc.
        """
        hours = metrics.get("train_time_hours", 0)
        h = int(hours)
        m = int((hours - h) * 60)
        duration = f"{h}h{m:02d}m" if h > 0 else f"{m}min"

        map50  = metrics.get("mAP50", 0)
        map95  = metrics.get("mAP50_95", 0)
        prec   = metrics.get("precision", 0)
        rec    = metrics.get("recall", 0)
        f1     = metrics.get("f1", 0)

        total_epochs = metrics.get("total_epochs", "?")
        max_epochs   = metrics.get("max_epochs", total_epochs)
        early_stop   = isinstance(total_epochs, int) and isinstance(max_epochs, int) and total_epochs < max_epochs
        epochs_line  = f"{total_epochs}/{max_epochs} <i>(early stop)</i>" if early_stop else f"{total_epochs}"

        text = (
            f"✅ <b>COMPLETED</b>\n"
            f"<code>{experiment}</code>\n"
            f"\n"
            # mAP50: standard benchmark metric, mean precision over all recall thresholds, with IoU>=0.5
            f"📊 mAP50    : <b>{map50:.4f}</b>  <i>(standard benchmark, IoU>=50%)</i>\n"
            # F1: harmonic mean of precision and recall, indicates balance between "hitting" and "not missing"
            f"⚖️ F1       : <b>{f1:.4f}</b>  <i>(precision/recall balance)</i>\n"
            f"\n"
            # Precision: of the detections made, how many were real objects
            f"🎯 Precision: {prec:.4f}  <i>(of the detections, how many correct)</i>\n"
            # Recall: of the real objects, how many were detected
            f"🔍 Recall   : {rec:.4f}  <i>(of the real objects, how many found)</i>\n"
            # mAP50-95: stricter metric, requires IoU between 50% and 95%
            f"📐 mAP50-95 : {map95:.4f}  <i>(strict: IoU 50-95%)</i>\n"
            f"\n"
            f"🔁 Epochs   : {epochs_line}\n"
            f"⏱️ Duration : {duration}\n"
        )
        self.send_message(text)

    def send_failure(self, experiment: str, error: Exception) -> None:
        """
        Notify an experiment failure with a summary of the error.

        Sends only the last 3 lines of the traceback to avoid cluttering the chat.
        The full log stays in the Hydra output files.

        Args:
            experiment (str): experiment name
            error (Exception): exception caught in the run.py try/except block
        """
        tb_lines = traceback.format_exc().strip().splitlines()
        tb_short = "\n".join(tb_lines[-3:])

        text = (
            f"❌ <b>FAILED</b>\n"
            f"<code>{experiment}</code>\n"
            f"\n"
            f"<code>{type(error).__name__}: {str(error)[:200]}</code>\n"
            f"\n"
            f"<pre>{tb_short}</pre>"
        )
        self.send_message(text)


class _NullNotifier(TelegramNotifier):
    """
    Inert TelegramNotifier implementation for when credentials are not configured.

    Absorbs all calls silently; code that uses the notifier does not need to
    check whether Telegram is configured.
    """

    def __init__(self) -> None:
        # Does not call super().__init__; there are no credentials
        pass

    def send_message(self, text: str) -> bool:
        return False  # Does nothing, does not log

    def send_separator(self) -> None:
        pass

    def send_start(self, *args, **kwargs) -> None:
        pass

    def send_success(self, *args, **kwargs) -> None:
        pass

    def send_failure(self, *args, **kwargs) -> None:
        pass

    def send_document(self, *args, **kwargs) -> bool:
        return False
