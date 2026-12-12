# Security policy

## Supported versions

Only the current release series is supported. `shum --version` prints the
version; the project is pre-1.0, so incompatible changes are released as minor
versions.

## Reporting a vulnerability

Report privately through GitHub's *Report a vulnerability* form on this
repository. Do not send reports to an address taken from a commit: the
commit identity is a noreply GitHub address.
Do not open a public issue for a vulnerability that is not yet fixed. A useful
report includes the version, the configuration shape (which adapters, which
provider), the command, and the smallest input that reproduces the problem.

Do not include private audio, transcripts, model files, tokens or personal
paths in the report. A short description and a synthetic example are enough.

## Threat model

shum runs locally on recorded audio and shells out to a fixed set of Python
worker processes. It does not run a public server.

* **Agent API**: `shum api` speaks JSON lines on stdin/stdout. The optional
  loopback HTTP frontend (`scripts/shum_headless.py`) binds IPv4 loopback only,
  requires an owner-only token file with mode `0600`, and rejects browser
  origins. A token holder can do everything the CLI can do, including
  `installation.setup`, which accepts absolute layout directories and can add a
  directory to shell startup files. Treat the token as full local access.
* **Adapters**: adapter commands come from the user's configuration file. A
  configuration file is trusted input; do not point adapters at programs you
  do not trust.
* **Models**: downloaded weights are verified against pinned revisions and
  hashes where the adapter declares them. For generic Hugging Face roles the
  recorded manifest is self-consistent with the bytes on disk; it is not proof
  that the upstream repository was not changed.
* **Private data**: transcripts and audio stay in the project directory.
  Review passes send transcript text to the configured LLM provider, and only
  when review is enabled. Diagnostics record durations, counts and memory, not
  speech.

## What is not a vulnerability

* A local user who can already edit the configuration file, the project
  directory or the adapter scripts can run code as that user; that is by
  design.
* Model accuracy, hallucinations and speaker mistakes are quality issues, not
  security issues. Report them in the issue tracker with the adapter, model
  revision and a synthetic example.
* Resource exhaustion of a job the user started themselves is expected
  behaviour; the documented guards are best-effort admission checks.
