# Security reports

Use GitHub's private vulnerability reporting option in the repository's
Security tab if available. If unavailable, open a public issue asking for
a private contact without disclosing sensitive details. Include the affected
revision, OS, command and a minimal non-sensitive reproducer in the private report.

## Checking archives

Use `trit -t file.trit` to validate an entire stream before consuming it.
The checksums detect corruption. They do not authenticate the sender.
File extraction publishes the destination after verification. Output to
stdout may already contain bytes if a later check fails. For untrusted inputs,
use a separate working directory and system resource limits. The CLI memory
budget estimates parallelism and cannot enforce process-wide limits.
