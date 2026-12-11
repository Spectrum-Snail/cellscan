# Contributing to cellscan

Contributions are accepted under the GNU Affero General Public License, version 3.0 or later (AGPL-3.0-or-later). By submitting a pull request, you agree to license your work under this licence.

## Development Setup

cellscan requires Python 3.12. Set up a virtual environment and install the development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Build the adapted C/C++ helper tools under `tools/` using the build scripts:

```bash
./scripts/build_srsran.sh
```

Run the other `./scripts/build_*.sh` helpers as needed for the C tools.

## Running Tests

Run the test suite without hardware:

```bash
python -m pytest tests/ -q
```

- Tests marked `hardware` are skipped by default.
- Some tests skip when srsRAN helper binaries are not built.

## Code Style

- Use Python 3.12 conventions with type hints, dataclasses, `pathlib`, and `argparse`.
- Use `logging` for diagnostics. Never use `print`.
- Place radio constants in `cellscan/model/*_constants.py`. Cite the 3GPP specification, release, and table or clause inline. Mark uncertain values with `TODO(spec)`.
- Parsers must be pure functions tested against synthetic tool output or upstream reference vectors.
- Never assume command-line flags or output formats of external tools; read them from the tool's source and real output.
- Report power levels relative to a measured noise floor, never as calibrated dBm.

## Fixture Policy

Contributors must not add recordings, logs, or fixtures that contain real network identities or any location data. Prohibited data includes:
- Real PLMN codes
- Cell identities
- Tracking or location area codes
- A real cell's physical cell ID together with its real frequency

Use the test network PLMN `001-01` or invented test identities. Construct public fixtures from synthetic signals, transcripts, or documented upstream test vectors. Keep field-derived payloads, measurements, capture timestamps, host snapshots, and local filesystem paths out of public fixtures and their documentation.

## Pull Requests

- Submit one change per pull request.
- Include automated tests with every change.
