# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select capture implementations without importing a backend eagerly."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

from cellscan.capture.base import DEFAULT_CAPTURE_BACKEND, Capturer
from cellscan.capture.capabilities import DeviceCapabilities

DEFAULT_BACKEND = DEFAULT_CAPTURE_BACKEND

# Package path, one-shot class name, session class name, capabilities
# location ("module.ATTRIBUTE"). Class names are relative to the package so the
# implementations can live in separate modules without importing any until it
# is selected.
_BACKENDS: dict[str, tuple[str, str, str | None, str]] = {
    "ota": (
        "cellscan.capture",
        "ota_runner.OtaCapturer",
        "persistent_runner.PersistentOtaCapturer",
        "ota_capabilities.CAPABILITIES",
    ),
    # Recorded SigMF input: no session class, no radio, no survey.
    "file": (
        "cellscan.capture",
        "file_runner.FileCapturer",
        None,
        "file_capabilities.CAPABILITIES",
    ),
    # UHD capture backend: receive-only USRP, one-shot and persistent.
    "uhd": (
        "cellscan.capture",
        "uhd_runner.UhdCapturer",
        "uhd_session.UhdSession",
        "uhd_capabilities.CAPABILITIES",
    ),
}


def default_backend() -> str:
    """Return the configured backend, defaulting to the OTA wrapper."""
    configured = os.environ.get("CELLSCAN_CAPTURE_BACKEND")
    if configured is not None:
        return configured
    if "ota" in available_backends():
        return DEFAULT_BACKEND
    raise ValueError(
        "no default capture backend exists; available backends: "
        f"{available_backends()}; set CELLSCAN_CAPTURE_BACKEND=uhd or file"
    )


def available_backends() -> tuple[str, ...]:
    """Return the registered backend names."""
    return tuple(
        name for name in _BACKENDS
        if name != "ota" or importlib.util.find_spec("cellscan.capture.ota_runner") is not None
    )


def _backend_entry(backend: str | None) -> tuple[str, str, str | None, str]:
    name = default_backend() if backend is None else backend
    try:
        if name not in available_backends():
            raise KeyError(name)
        return _BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"unknown capture backend {name!r}; available backends: {available_backends()}"
        ) from None


def _capturer_class(backend: str | None, *, session: bool) -> type[Capturer]:
    package, one_shot_name, session_name, _ = _backend_entry(backend)
    if session and session_name is None:
        name = default_backend() if backend is None else backend
        detail = "survey from files is not supported" if name == "file" else "survey is not supported"
        raise ValueError(
            f"capture backend {name!r} has no session: {detail}"
        )
    class_path = session_name if session else one_shot_name
    module_name, _, class_name = class_path.rpartition(".")
    module = importlib.import_module(f"{package}.{module_name}")
    return getattr(module, class_name)


def open_capturer(backend: str | None = None, **kwargs: Any) -> Capturer:
    """Construct the selected one-shot capturer, forwarding its arguments."""
    return _capturer_class(backend, session=False)(**kwargs)


def open_session(backend: str | None = None, **kwargs: Any) -> Capturer:
    """Construct the selected context-manager session, without entering it."""
    return _capturer_class(backend, session=True)(**kwargs)


def device_capabilities(backend: str | None = None) -> DeviceCapabilities:
    """Return the selected backend's device limits, importing only that data."""
    package, _, _, location = _backend_entry(backend)
    module_name, _, attribute = location.rpartition(".")
    module = importlib.import_module(f"{package}.{module_name}")
    return getattr(module, attribute)


def configured_device_capabilities() -> DeviceCapabilities:
    """Import-time defaults for module-level constants.

    The configured (or default OTA) backend's limits. With neither, the
    `file` backend's: a run with no live backend can only read a recording,
    and those limits mean "no device constraint" (file_capabilities.py)."""
    if "CELLSCAN_CAPTURE_BACKEND" not in os.environ and "ota" not in available_backends():
        return device_capabilities("file")
    return device_capabilities()


def ota_default_binary_path() -> "Path | None":
    """The OTA backend's default executable, or None when that backend is not
    installed. Imported lazily so this module never needs the private files."""
    if "ota" not in available_backends():
        return None
    from cellscan.capture.ota_runner import default_binary_path

    return default_binary_path()


def capture_process_names() -> tuple[str, ...]:
    """Return distinct capture-tool command names across available backends."""
    return tuple(dict.fromkeys(
        name
        for backend in available_backends()
        for name in device_capabilities(backend).capture_process_names
    ))
