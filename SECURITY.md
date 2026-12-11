# Security Policy

## Reporting a Vulnerability

Report vulnerabilities privately via GitHub's private vulnerability reporting feature on the repository. Do not open public issues or pull requests for security problems. Reports are reviewed by the maintainers.

There is no bounty programme or financial reward.

## Threat Model and Input Handling

A recording file is untrusted input. cellscan must safely process untrusted recordings and untrusted external tool outputs without executing arbitrary code or exposing the host system.

## Scope

### In Scope
- cellscan code and scripts.
- Parsing and processing of untrusted recordings and external tool output.

### Out of Scope
- Vulnerabilities in underlying third-party tools and libraries, including srsRAN, gr-gsm, and UHD. Report these issues upstream to their respective maintainers.
