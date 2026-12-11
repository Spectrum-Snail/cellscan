# SPDX-License-Identifier: AGPL-3.0-or-later
"""DecoderPlugin protocol: technology, required_sample_rate(),
required_dwell_s(), decode().

Defined exactly as docs/ARCHITECTURE.md §5 specifies. See
docs/PLUGIN_CONTRACT.md for the CellReport contract each plugin's decode()
must satisfy.

`required_dwell_s` was added in M15 Stage E (docs/ARCHITECTURE.md D24). Before
that, capture duration was a `cellscan.cli` literal per subcommand
(`--duration`'s default), which a plugin never declared and a caller other
than the CLI could not discover. The survey needed exactly that: a targeted
re-capture has to ask "how long does GSM/WCDMA/LTE need to dwell here" without
knowing which technology it is asking, which `required_sample_rate` already
solved for rate and nothing solved for duration. Adding the method is an
extension of this protocol, not a change to `PLUGIN_CONTRACT.md`'s frozen
`CellReport` schema (§1) -- no plugin's output type or `schema_version`
changes.

**`decode_with_hint` and `hint_from_row` are a second, OPTIONAL extension**
(survey speed plan phase 3, docs/PLUGIN_CONTRACT.md §6): Stage E's dispatcher
(`tools/survey_dispatch_capture.py`) already has Stage C's classification
evidence for a `classified` row by the time it decodes it -- LTE's confirmed
`n_rb`, NR's confirmed `scs_khz`/`duplex` -- and can hand it to the plugin as
a *hint* to skip a redundant search pass, never to skip real verification.
Neither method is part of the required protocol below: a plugin that has no
use for a hint (WCDMA, GSM) simply does not define them, and the dispatcher
`hasattr()`-checks before calling either. Where a plugin does define them:

    @staticmethod
    def hint_from_row(row: Mapping[str, Any]) -> dict[str, Any] | None: ...
    def decode_with_hint(
        self, capture: CaptureResult, hint: Mapping[str, Any] | None
    ) -> list[CellReport]: ...

`hint_from_row` is a pure function from one `scores.jsonl` row to a small,
picklable, technology-specific hint dict (or `None` if the row carries
nothing usable) -- kept on the plugin, not the dispatcher, so the dispatcher
never branches on a technology name to build one (CLAUDE.md §2).
`decode_with_hint(capture, hint=None)` **must behave exactly like
`decode(capture)`** -- same reports, same `CellReport` fields -- whenever
`hint` is `None` or the plugin finds it unusable; a usable hint may only
change *which search runs first*, with a mandatory fall-back to the same
full search `decode()` always ran whenever the hinted attempt does not
itself produce a decodable result. `CellReport`'s schema is unchanged either
way; no `schema_version` bump.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol

from cellscan.capture.base import CaptureResult
from cellscan.model.cell_report import CellReport


class DecoderPlugin(Protocol):
    technology: str  # "lte"

    def required_sample_rate(self, bandwidth_hz: float) -> float: ...

    def required_dwell_s(self, bandwidth_hz: float) -> float: ...

    def decode(self, capture: CaptureResult) -> list[CellReport]: ...

    # Optional extension -- see the module docstring. Not every plugin
    # implements these two; callers must hasattr()-check rather than assume
    # they exist, which is why they are documented here rather than declared
    # as abstract Protocol members every plugin must satisfy.
    #
    # def decode_with_hint(
    #     self, capture: CaptureResult, hint: Mapping[str, Any] | None
    # ) -> list[CellReport]: ...
    #
    # @staticmethod
    # def hint_from_row(row: Mapping[str, Any]) -> dict[str, Any] | None: ...
