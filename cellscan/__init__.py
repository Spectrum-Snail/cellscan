# SPDX-License-Identifier: AGPL-3.0-or-later
"""cellscan — orchestrator for cellular downlink decoding over SoapySDR.

Wraps mature open-source decoders (srsRAN_4G) and normalizes their output
into the CellReport schema defined in docs/PLUGIN_CONTRACT.md.
"""
