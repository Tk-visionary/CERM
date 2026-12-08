# Research lineage

CERM keeps the installable library and its research record separate.

The public repository contains promoted library code, package tests,
documentation, examples, and release engineering. Experimental studies,
negative results, preregistrations, benchmark protocols, and research-lineage
metadata are maintained in a separate research workspace.

That research record will be published separately after its own provenance,
privacy, and release audit. Until then, no public URL is provided here.

A research mechanism is not considered part of the public CERM contract merely
because it was explored during development. Promotion into this repository
requires an explicit implementation and validation decision.

## Structured adaptive alpha integration

The private `cerm._internal.structured` implementation is derived from the
Stage182 regression, Stage186 initial compiler, Stage188 logistic solver,
and Stage191 histogram correction research. Shared internal source retains
the numerical algorithms used for those experiments; unused research
branches are not additional public interfaces. Optional C kernels ship as
source with a compiler-free reference path. The later nearest-neighbor
classification and adaptive spline refinements are not promoted because
they did not show a sufficiently reliable speed/accuracy advantage.
See [structured adaptive models](docs/structured_adaptive.md) for the
public contract and evidence boundaries.
