# Security notes

Do not load untrusted joblib files, training caches, compiled packages, shared
libraries, or export manifests. Native compilation executes a local compiler
and loads its output into the Python process.

Checksum verification detects corruption but does not make an artifact safe.
See the repository-level `SECURITY.md` for the reporting and support policy.

Export manifests require relative contained artifact paths, recorded byte counts,
and SHA-256 digests. Native predictor symbols are restricted to supported CERM
ABI entry points. Integrity checks do not authenticate a publisher: never load
joblib or native artifacts from an untrusted source.
