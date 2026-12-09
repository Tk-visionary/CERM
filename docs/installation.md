# Installation

CERM supports Python 3.10--3.13. Install a released package with:

```bash
python -m pip install CERM
```

The current documentation describes the development source; the last
published wheel may still use the historical defaults. To use the new API:


```bash
git clone https://github.com/Tk-visionary/CERM.git
cd CERM
python -m pip install -e .
```

Required numerical libraries are declared in pyproject.toml. The optional
structured C kernels are compiled lazily from bundled source on supported
systems, with NumPy/SciPy fallbacks when compilation is unavailable.
Set CERM_PERTURBATION_PYTHON=1 to force the reference kernels. No extra
machine-learning package is needed. Portable deployment needs only the numerical runtime dependencies;
see [API reference](api_reference.md#portable-inference).

See [development](development.md) for reproducible CI environments.


## Optional fused C++ acceleration

Stage206 includes an experimental fused C++17 training backend for the
structured squared-regression and binary-classification hot paths.
Opt in with the environment variable:

```bash
CERM_FUSED_CPP=1 python train.py
```

A C++17 compiler named c++ is required on a supported POSIX system.
The source is bundled in the pure Python wheel, compiled lazily in a
temporary directory once per process, and loaded using ctypes. No
network access or changes to the installed package are needed.
Compilation failure or unavailable compiler falls back to the
established implementation. CERM_PERTURBATION_PYTHON=1 disables
both the C and C++ optional kernels. The default does not compile the
new C++ source; repeated fits can amortize its cold compilation cost.
Portable inference does not depend on these kernels.


## Experimental design and curvature reuse (Stage207)

```bash
CERM_FUSED_CPP=1 CERM_REUSE_207=1 python train.py
```

This opt-in route reuses the already assembled inner-split regression
design and the binary histogram head's curvature factor. All retained
candidate sets and full-row coefficient objectives are unchanged; finite
precision and iterative stopping can differ. In environments with no
recognized optimized BLAS, it also tries locally compiled C++17
weighted Gram and PCG kernels. Recognized tuned BLAS stays on the
established BLAS route. This is a conservative library-detection
heuristic, not a performance certificate. Compilation uses the local
CPU's instruction set; the wheel contains source only.

Experimental approximate residual-view selection is separate:

```bash
CERM_FUSED_CPP=1 CERM_REUSE_207=1 CERM_VIEW_RACE_207=adaptive python train.py
```

For large enough inner validation sets, rank views on a bounded pilot,
then evaluate four to six promoted views on every inner validation row
(up to eight in the nonpositive-gain safeguard). This can change the
selected residual geometry and prediction accuracy. It is not enabled
by the reuse flag alone. Small validation sets use the full bank.
Use the full bank when accuracy preservation is essential.

Research overrides CERM_CURVATURE_207=off/native/auto and
CERM_FINAL_REUSE_207=off/scale/add permit separate timing and numerical
checks. CERM_PERTURBATION_PYTHON=1 still disables native compilation.
The default remains Stage206's full-view training policy; portable v1
inference requires none of these settings.


## Shared neighbor moments (Stage208)

Opt in to the bandwidth-preserving local-moment kernel:

```bash
CERM_FUSED_CPP=1 CERM_REUSE_207=1 CERM_GRAM_208=1 python train.py
```

It reuses donor coordinate products across k=8,16,32,64, but retains
each original Gaussian bandwidth, normalization and ridge penalty.
The existing neighbor query and portable evaluator are unchanged.
Supported local dimensions are 1..32, at most 64 neighbors.

Independently set CERM_METRIC_208=fused for experimental shared-tree
query and local-moment evaluation. The alternative triple and exact
settings materialize query arrays for research comparisons. These
modes may select different neighbors from the previous approximate
SciPy search, even when using exact distance search (ties and changed
search tolerance). They may change model accuracy. Both Stage208
switches are off by default. CERM_PERTURBATION_PYTHON=1 retains the
compiler-free fallback. All kernels are locally compiled from bundled
source and are not required for portable inference.


## Experimental migrated-head optimization (Stage209)

Enable the preconditioned coefficient solver for Huber, joint softmax,
and independent logistic vector heads with at least 256 rows:

```bash
CERM_HEAD_209=1 python train.py
```

The loss and diagonal coefficient penalty remain unchanged in the
original coordinates. The solver rechecks the original gradient and
falls back to the original L-BFGS route if its numerical criterion is
not met. Small systems retain the original path. Sample weights are
supported by this solver. It does not change the basis.

Separately, CERM_BASIS_209=guarded enables an experimental tensor
enrichment on unweighted Huber and multi-output squared regression
(with at least 256 rows, at most 64 adapted features). It may change
prediction accuracy and increase training cost. The inner holdout
controls acceptance, not an out-of-sample guarantee. Use both flags
when experimenting with Huber enrichment. The two flags default off;
no portable format or public signature changes are required.


## Experimental multiclass optimization and local structure (Stage210)

Enable the shared-curvature Newton-PCG coefficient solver:

```bash
CERM_HEAD_209=1 CERM_MULTICLASS_210=newton python train.py
```

The loss, active dictionary and ridge objective are unchanged. The
contrast-only L-BFGS control is CERM_MULTICLASS_210=contrast. The
Newton route is bounded to 256..50000 rows, at most 320 active
coefficients per class and at most 32 classes, with the established
preconditioned L-BFGS fallback. Smaller systems retain the original
route. Sample weights are supported.

Set CERM_MULTICLASS_210=adaptive to also try validation-gated
regularization and shared local-kernel basis selection for unweighted
multiclass tasks (at least 256 rows, at most 64 adapted features and
32 classes, at least four training rows per class). This can change
the learned representation and prediction accuracy. It may increase
CPU costs, especially on unoptimized BLAS. The holdout is downstream
of the outer-training input adapter; it is not independent of wide
supervised input screening. Rejected proposals fall back to the
original dictionary and the new coefficient solver. Off by default.
No public signature or portable format-version change.


## Experimental multi-output shared moments (Stage211)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_211=profile python train.py
```

The profile mode batches the Stage209 reference dictionary screen,
shares coordinates and interaction moments, and uses exact quadratic
Schur updates and additive Gram statistics. It targets the same
Stage209 guarded enrichment policy. Different floating-point
summation orders can change tied or nearly tied selections; this
is not a bitwise equivalence guarantee.

Set CERM_MULTIOUTPUT_211=adaptive to additionally propose finer
univariate and tensor splines from the remaining residual after the
first accepted span. This may increase precision or training cost
and can worsen held-out performance under distribution shift.
Both modes are experimental, default off, and take precedence over
the Stage209 guarded switch on unweighted multi-output squared
regression. Scope: 256..100000 rows, <=64 adapted features and outputs,
with n*(3*d+97)<=20 million design-size budget. Other cases retain
the original reference route. Nonuniform observation weights are
not supported by the new structure search. Existing offset handling,
distribution calibration and portable v1 remain available.


## Experimental sparse moments and logarithmic multi-output pilots (Stage212)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_212=exact python train.py
```

The exact mode implements the Stage211 adaptive policy with sparse
spline moments and reusable Gram blocks. The optional compiler is
not required: dense NumPy/SciPy moments remain available. Summation
order and near-tied dictionary scores may differ; not a bitwise or
universal accuracy guarantee.

Set CERM_MULTIOUTPUT_212=log to also bound the structure pilot by
ceil(32 log2(n)^2) rows, with full-row search retained when that
budget is at least 35% of n. Accepted structure, or a reference
dictionary compiled on the same pilot after rejection, receives an
exact full-training ridge refit in 4096-row design blocks. This can
change prediction accuracy even after rejection. The sampled branch
does not need the Stage211 full-design size cap; the pilot still
obeys that cap. Neither mode is enabled by default. These options
take precedence over Stage211 for eligible unweighted multi-output
squared regression (at least 256 rows, up to 64 adapted features
and 64 outputs). Other cases retain the reference path. No public
signature, dependency or portable format-version change.


## Experimental informative multi-output discovery (Stage213)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_213=shared python train.py
```

The shared mode preserves the Stage212 outer logarithmic pilot
and its uniform fitting/validation split. Estimate residual spline
shapes from all inner fitting rows, reusing sparse sufficient
statistics, while conditional candidate selection uses 768 uniform
rows (or all available rows if smaller). Re-sample the discovery
rows after the first accepted dictionary.

Set CERM_MULTIOUTPUT_213=informative to additionally select the
candidate-discovery sample by finite-pool moment-variance criteria.
Choose a partition from residual-important rank cells and
energy/leverage strata. Blend proportional and Neyman allocations;
reduce the candidate sample budget only when its predicted proxy
variance is no larger than uniform sampling at the original budget.
Use inverse-inclusion weights with the original discovery mass for
the conditional Schur screen. This does not weight the final fit.
If no beneficial partition/budget is found, retain uniform sampling.

Both switches take precedence over Stage211/212 only for the
eligible unweighted multi-output squared path. They preserve the
existing outer pilot cap and the exact full-training ridge solve.
The full-row branch uses its original bounded-size rules. The
finite-population variance criterion applies only to the compact
proxy, not to test RMSE; selection overhead may exceed savings
from a smaller sample. Both modes remain experimental and off by
default. No public signature, dependency, native ABI, or portable
format change.


## Experimental direct moment discovery (Stage214)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_214=moment python train.py
```

The moment mode retains Stage212's outer pilot and uniform inner
fit/validation partition. It removes the separate informative or
uniform row-selection step from the conditional candidate screen:
use full-inner-pool exact response moments and a signed bucket
curvature sketch of at most 768 rows. Sparse spline shape generation
also produces the support sketch, allowing unclipped directions to
reuse its statistics. Clipped or primitive candidates use a direct
moment evaluator. The initial primitive dictionary screen and the
wide pair shortlist can still sample rows; this is not a completely
sampling-free estimator. The final fit uses all training rows and
the original ridge objective.

Set CERM_MULTIOUTPUT_214=compiled to retain Stage213 shared uniform
candidate selection while using the same native mixed-recipe
renderer for the accepted dictionary. The new renderer is optional
and falls back to the existing Python/NumPy implementation for
unsupported recipes or unavailable compiler. No new dependency,
public signature or portable format. Both modes take precedence
over earlier switches on eligible unweighted multi-output squared
regression and are off by default. Finite precision, near ties and
approximate candidate curvature may change selected structures.


## Experimental exact moment ledger (Stage215)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_215=moment python train.py
```

The moment arm retains the Stage214 direct moment screen and native
accepted-dictionary renderer. The compiled arm retains the Stage214
shared uniform screen and renderer. Both carry the exact accepted
pilot Gram and response cross-product through the full-data fit,
accumulating only the disjoint complement of the pilot. The moment
arm also reuses exact discovery response moments and active Gram
diagonals. Large location-to-scale target ratios retain direct
response products to limit cancellation. The approximate sketch
covariance is never added to the final normal equations.

The ledger is transient, not part of the fitted or portable model.
For sampled fits, diagnostics report exact_moment_ledger, reused_fit_rows,
and refit_rows (the number of rows in the extra complement pass).
Full-row search has no extra streamed refit and reports zero for
both counters; it retains the original exact inner/validation moment
fit. Both experimental switches are off by default and take precedence
over the earlier eligible unweighted multi-output squared modes.
No public signature, dependency, native ABI, or portable version
change. Floating-point summation, near ties and validation boundaries
can differ; equality of all selected dictionaries is not guaranteed.


## Experimental shared-support final solver (Stage216)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_216=auto python train.py
```

The auto arm retains Stage215 moment discovery and its exact pilot
ledger. On a sampled fit with sufficiently rich shared-support
functions, accumulate sparse knot-overlap moments once on the
complement. Solve the original ridge objective without forming its
full accepted-column complement Gram. Where the coefficient space
has a substantially smaller exact right span, solve the reduced
dense system; otherwise use a pilot-preconditioned conjugate-gradient
operator on sparse overlap moments. This is not a promise that the
original pilot Gram or every internal matrix is sparse.

The conservative gate requires at least 96 accepted columns,
4096 complement rows, at most one quarter as many possible nonzero
support entries per row as accepted columns, and at most twice as
many support atoms as accepted columns. The atom count is capped at
2048 and a conservative sparse-workspace estimate at 192 MiB; these
are not process-RSS caps. On a gate, workspace, or iterative
certificate failure, use the original exact streamed Gram fit, with
an optional fused fine/coarse coordinate and recipe renderer.
The reduced direct branch requires reduced width <= .75 of the
original width. Set CERM_MULTIOUTPUT_216=overlap to force an
overlap/CG attempt subject to the workspace and numerical guards
(research only; may be substantially slower). Set
CERM_MULTIOUTPUT_216=fused to use only the nested native renderer
and the exact Stage215 streamed fit. Compiler-free and unsupported
recipe paths retain the original evaluator. The full-row and
nonuniform-weight routes do not use the overlap solver.

These modes take precedence over the earlier eligible unweighted
multi-output squared routes, but remain off by default. No public
signature, dependency or portable format change. The support
factorization preserves functions and the original ridge in real
arithmetic, not bitwise summation or an unconditional speedup.


## Experimental adaptive shared local spaces (Stage217)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_217=multi python train.py
```

The multi mode retains the Stage216 moment-selected parent
dictionary and expands shared spatial spline blocks only when
inner validation improves. Up to two expansion rounds and 64
additional canonical node functions are allowed. Both coarse and
fine resolutions are scored from one sparse-support moment pass
per coordinate family. A bounded shortlist is selected by joint
conditional block Schur gains; exact inner profiles validate
complete block prefixes. Set CERM_MULTIOUTPUT_217=compact for
one round and at most 32 additional nodes. These are accuracy
extensions, not guaranteed faster replacements for Stage216.

The outer pilot and original uniform inner fitting/validation split
are unchanged. The parent resolution determines the candidate
grid pair; selecting a patch does not require a complete coarse
nodal basis or enforce a globally conforming adaptive mesh. On
sampled fits with at least eight accepted local nodes, the final
complement solver renders the dense parent block and accumulates
the exact sparse local response/cross/overlap blocks. It solves
the original ridge by eliminating the global block, without
constructing the full population-by-local design. Native support
moment accumulation shares the nested coordinate lookup; the
compiler-free path uses bounded CSR blocks. A numerical failure
retains Stage216's direct final solver. Full-row fits use exact
profile moments. Nonuniform weighted and other task routes are
unchanged. No new public signature, dependency, or portable
format: all accepted functions serialize as original tensor/proj
recipes. Both modes are opt-in, off by default.


## Experimental unified function/space/resolution competition (Stage218)

```bash
CERM_FUSED_CPP=1 CERM_MULTIOUTPUT_218=balanced python train.py
```

Both Stage218 modes replace the separate Stage216 direction-search
and Stage217 local-expansion sequence with a single conditional
block selection policy on the existing logarithmic pilot. Start
from the primitive ProfileBasis, allow primitive corrections,
learned residual spline directions and canonical spatial blocks
to compete on both coarse and fine grids, and validate complete
block prefixes with the existing inner guard. Lean uses at most
two rounds, 24 new columns per round (48 total), and four axis
plus four pair coordinate families for detailed search. Balanced
uses three rounds (72 total), six axis plus six pair families.
The broad scan is independent of these detailed-family caps.
Both settings stop on rejected expansions or a numerical/workspace
stop, keeping the accepted prefix; an empty selection retains
the existing reference fallback. The settings are experimental:
balanced is the higher-capacity arm, not an unconditional
accuracy guarantee. Lean can substantially worsen shifted real
data and high-output tasks.

Use exact knot prolongation to restrict fine support moments
to coarse moments and share label-independent fine/coarse Gram
and signed sketch geometry across residual rounds. A 48 MiB
LRU cap applies to cached NumPy geometry arrays, not all
transient workspace or process RSS. Compute full sketches only
for shortlisted families. Stage218 reuses the existing optional
native sparse support kernels; compiler-free paths use bounded
blocks. Final coefficients use the original ridge objective
and exact pilot ledger, with Stage217 sparse local refit for
a sufficiently large canonical local suffix and Stage216
direct fallback. Original portable recipes and public API
remain unchanged. Nonuniform-weight and other loss routes
are unchanged. Both modes are off by default.

### Experimental Stage227 multiclass classifier

```bash
CERM_MULTICLASS_227=1 CERM_FUSED_CPP=1 python train.py
```

Use the usual `CERMClassifier(random_state=...).fit(X, y)`. The Stage227
mixture is an explicit opt-in for unweighted multiclass problems with at
least 256 rows and at most 32 classes and 64 adapted features, subject to
class coverage and convergence checks. Unsupported cases fall back to the
existing classifier path. It retains a bounded discovery pilot and donor
set (at most 32768 donors); full training is not polylogarithmic.
Set `CERM_PERTURBATION_PYTHON=1` to disable optional native kernels.

Portable files for this route contain transformed donor coordinates and
class labels. Treat them as potentially sensitive training-derived data.
Use the current portable reader/runtime archive; previous readers reject
the new mixture field rather than silently ignoring it. The default
classifier and existing portable files are unchanged.
