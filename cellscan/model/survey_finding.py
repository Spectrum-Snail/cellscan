# SPDX-License-Identifier: AGPL-3.0-or-later
"""Survey outcomes -- M15 Stage D, docs/ARCHITECTURE.md D21/D22.

`CellReport` (docs/PLUGIN_CONTRACT.md §1) presupposes that a technology was
identified and that a cell was found. A survey candidate may have neither: the
sweep can see energy at a legal raster centre, fail to classify it, and that is
a *finding*, not a nothing. ROADMAP.md M15 design decision 5 names the two
states the frozen schema cannot express:

* **energy present, no technology matched**
* **technology matched, decode failed**

This module holds the record that carries them. It does **not** touch
`CellReport`: the contract is frozen and `schema_version` stays `"1.0"`. A
`SurveyFinding` *references* a `CellReport`'s stored rows when one exists, and
stands alone when one does not. The argument for this and against extending
`CellReport.confidence` is recorded as decision **D21**.

Two record types:

`Sweep`
    One survey run. Identifier, start and finish time, the location it was run
    from (docs/REPORTING.md §4, M7's ``--location-*`` flags) and the tile plan
    it used, so that two sweeps of the same plan from the same place can be
    compared row for row. Decision **D22**.

`SurveyFinding`
    One candidate centre within one sweep, and what became of it. Fans out
    one-tile-to-many-candidates; each finding then fans out to however many
    cells the decoder found, through the *existing* `CellReport` path
    (docs/PLUGIN_CONTRACT.md §2 rule 5, docs/WCDMA_DECODER.md §6 item 1). No
    second deduplication mechanism: cells are still deduplicated by
    docs/REPORTING.md §2's key ladder and nothing here changes it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

SURVEY_SCHEMA_VERSION = "1.0"
"""Version of the survey-finding record, **not** of `CellReport`. The plugin
contract's `schema_version` is untouched by M15 Stage D and stays `"1.0"`."""


class SurveyOutcome(str, Enum):
    """The five states a survey finding can be in.

    The first three are exactly `CellReport.confidence`
    (docs/PLUGIN_CONTRACT.md §2 rule 2) and a finding in one of them always
    references a stored `CellReport`. The last two are M15 design decision 5's
    new states and reference no cell at all.

    One sentence each, as Stage D requires:

"""

    DECODED = "decoded"
    PARTIAL = "partial"
    UNVERIFIED = "unverified"
    ENERGY_NO_MATCH = "energy_no_match"
    DECODE_FAILED = "decode_failed"

    @property
    def has_cell_report(self) -> bool:
        """True for the three states that reference a stored `CellReport`."""
        return self in _CELL_REPORT_OUTCOMES

    @property
    def is_survey_only(self) -> bool:
        """True for M15 design decision 5's two new states."""
        return not self.has_cell_report


_CELL_REPORT_OUTCOMES = frozenset(
    {SurveyOutcome.DECODED, SurveyOutcome.PARTIAL, SurveyOutcome.UNVERIFIED}
)

CELL_REPORT_CONFIDENCES = ("decoded", "partial", "unverified")
"""The `CellReport.confidence` values, unchanged -- docs/PLUGIN_CONTRACT.md §2."""


def outcome_for_confidence(confidence: str) -> SurveyOutcome:
    """Map a stored `CellReport.confidence` onto its survey outcome.

    Deliberately total over the contract's three values and raises on anything
    else rather than defaulting -- CLAUDE.md rule 8.
    """
    if confidence not in CELL_REPORT_CONFIDENCES:
        raise ValueError(
            f"{confidence!r} is not a CellReport.confidence value; "
            f"expected one of {CELL_REPORT_CONFIDENCES}"
        )
    return SurveyOutcome(confidence)


@dataclass(frozen=True)
class Sweep:
    """One survey run -- docs/ARCHITECTURE.md D22.

    `tile_plan` is the plan as executed, not as configured: a list of
    ``{"index", "centre_hz", "passband_hz"}`` dicts straight off
    `cellscan.survey.band_plan.tile_plan()`. It is stored verbatim so that two
    sweeps can be compared, and fingerprinted so that "same plan?" is one
    string comparison rather than a structural diff.
    """

    sweep_id: str                 # operator-supplied or generated, e.g. "example-sweep"
    started_utc: str              # ISO 8601
    finished_utc: str | None = None
    lat: float | None = None
    lon: float | None = None
    location_label: str | None = None
    location_source: str | None = None   # "manual" | "gps" | "estimated"
    tile_plan: list[dict[str, Any]] = field(default_factory=list)
    notes: str | None = None

    @property
    def tile_plan_fingerprint(self) -> str:
        """SHA-256 over the canonical tile plan. Two sweeps with the same
        fingerprint covered the same frequencies with the same passbands, which
        is the precondition for comparing their findings row for row."""
        canonical = json.dumps(self.tile_plan, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SurveyFinding:
    """One candidate centre within one sweep, and what became of it.

    A finding is not a cell and never becomes one. When a decoder produced
    `CellReport`s, each of those goes through `store.import_report()` exactly
    as a single-frequency CLI run's would, and the finding records the
    resulting observation and cell row ids. When no decoder ran, or one ran and
    produced nothing, the finding is the whole of the record.
    """

    outcome: SurveyOutcome
    timestamp_utc: str            # ISO 8601, of the capture this came from
    centre_freq_hz: float         # the raster-snapped candidate centre
    technology: str | None = None  # null for energy_no_match, by construction
    tile_index: int | None = None
    survey_schema_version: str = SURVEY_SCHEMA_VERSION

    block_low_hz: float | None = None
    block_high_hz: float | None = None
    occupied_bandwidth_hz: float | None = None
    peak_over_floor_db: float | None = None

    # --- what the classifier concluded (Stage C) ----------------------------
    classifier_outcome: str | None = None   # classify.Outcome value, when one ran
    surrogate_margin_db: float | None = None
    """The winning classifier's margin over its surrogate. This is what
    quantifies a ``decode_failed`` finding -- ROADMAP.md M15 Stage E task 3."""
    runner_up: str | None = None
    runner_up_margin_db: float | None = None

    # --- provenance ---------------------------------------------------------
    source: str | None = None     # "sigmf:<basename>" of the targeted capture, if any
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.outcome is SurveyOutcome.ENERGY_NO_MATCH and self.technology is not None:
            raise ValueError(
                "energy_no_match means no technology matched; "
                f"got technology={self.technology!r}"
            )
        if self.outcome is SurveyOutcome.DECODE_FAILED and self.technology is None:
            raise ValueError("decode_failed means a technology matched; technology is required")

    @property
    def finding_key(self) -> str:
        """Content hash, for idempotent re-import of a sweep's findings.

        Scoped per sweep by the caller (`store.import_finding` mixes the
        sweep's own id in), so re-importing one sweep is a no-op while a second
        sweep of the same frequency is a new finding -- which is the whole
        point of storing sweeps as first-class objects.
        """
        payload = {k: v for k, v in asdict(self).items()}
        payload["outcome"] = self.outcome.value
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["outcome"] = self.outcome.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SurveyFinding:
        data = dict(data)
        data["outcome"] = SurveyOutcome(data["outcome"])
        return cls(**data)
