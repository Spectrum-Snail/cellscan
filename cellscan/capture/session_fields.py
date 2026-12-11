# SPDX-License-Identifier: AGPL-3.0-or-later
# request fields that must stay constant across every capture() call in one
# session, and the PersistentOtaCapturer attribute each is checked against.
_SESSION_SCOPED_FIELDS = (
    "technology", "band", "antenna", "environment",
    "session_id", "location_id", "output_root",
)
