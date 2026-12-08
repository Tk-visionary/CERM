# Security policy

## Supported versions

CERM is alpha research software. Only the most recent alpha or development
release receives security fixes.

## Reporting

Do not publish suspected vulnerability details in a public issue.

Use GitHub Private Vulnerability Reporting for security-sensitive reports:

**Security → Report a vulnerability**

Please include enough detail to reproduce and assess the issue, but do not
include credentials, private data, or unrelated confidential artifacts.

Ordinary non-security bugs may be reported through the normal issue tracker.

## Untrusted artifacts

CERM supports trusted pickle/joblib persistence for fitted estimators.
Loading pickle/joblib can execute code. Never load an untrusted model.
The current source-compiled C kernels are bundled with the package,
not loaded from portable model files.

The structured portable v1 format does not deserialize Python objects
or load code from the model file. It uses bounded, typed arrays and a
fixed inference instruction set with structural validation. It still
requires trusted inputs: large/malicious files may exhaust resources,
and native numerical-library bugs are outside the format's guarantees.
Donor geometry and calibration residuals can contain sensitive data.

Checksum verification detects accidental corruption; it is not a sandbox and
does not establish that an artifact is trustworthy.

## Native compilation

The structured engine may lazily compile bundled C source and load
the resulting library in the training process. Use a controlled build
environment. CERM_PERTURBATION_PYTHON=1 disables these kernels; the
NumPy/SciPy reference fallback and portable inference need no compiler.
