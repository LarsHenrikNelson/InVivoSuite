"""Statistic-agnostic surrogate machinery for spike-train null models.

Null-model configuration objects, batched surrogate-train generation,
support counting, add-one Monte-Carlo p-values and the sequential
confidence-sequence (CSM) significance machinery live here, independent of
any statistic. Consumers generate surrogate trains with ``SurrogateStream``
and evaluate their own statistic on the drawn rows: the STTC wraps this in
``spike_functions.sttc_methods``, the PPC circular-shift null in
``spike_lfp_functions.spike_phase``.

Submodules:

- ``core`` - null registry and dispatch (``as_null_model``,
  ``prepare_trains``, ``null_prep``, ``SurrogateStream``,
  ``support_from_prep``) plus the renewal, IEI-shuffle and circular-shift
  nulls.
- ``jitter`` - the jitter family (spike-preserving displacement nulls).
- ``joint_isi`` - the joint-ISI dither (``JointISINull``), which moves
  spikes along constant-sum ISI lines weighted by the joint ISI density
  (symmetrized displacements by default; ``symmetric=False`` is the
  published method).
- ``operational`` - the operational-time dither (``OperationalDitherNull``),
  which dithers uniformly in integrated-rate time, keeping a (preferably
  caller-supplied) rate profile, and its joint-ISI counterpart
  (``OperationalJointISINull``), which applies the ``joint_isi`` kernel to
  the operational-time train.
- ``pattern`` - the pattern jitter (``PatternJitterNull``), which moves
  bursts rigidly within bins, keeping short ISIs exactly.
- ``population`` - ``PopulationRate``, which builds the rate profiles of the
  operational-time nulls from the other recorded units.
- ``glm`` - the point-process GLM null (``GLMNull``), which simulates both
  trains from models fitted to their recent spikes and covariates, and its
  building blocks (``fit_glm``, ``simulate_glm``).
- ``significance`` - ``surrogate_p_value`` and ``sequential_mc_test``.

Every public name is re-exported here, so
``from invivosuite.functions.surrogates import X`` is the stable import path.

Adding a null model:

1. Define a ``NamedTuple`` config whose parameters default to ``None`` when
   a caller-supplied fallback makes sense (as ``JitterNull.window`` falls
   back to ``null_prep(default_jitter_window=...)``). Jitter-family nulls go
   in ``jitter``, others in ``core`` or a new submodule.
2. Register it: a name string in ``core._NULL_MODELS``, the ``NullName``
   literal and the ``NullModel`` union.
3. Add a ``null_prep`` branch that validates the inputs and returns a
   ``NullPrep`` whose ``params`` hold every per-train constant, so that
   nothing is recomputed per chunk.
4. Add a ``SurrogateStream.draw`` branch calling a chunk builder that is
   vectorized across rows and returns sorted trains within the window.
5. Add a ``support_from_prep`` rule (continuous nulls report ``inf``).
6. Teach each consumer the new tag (the STTC's ``_SurrogateStream.draw``
   selects a kernel by matrix layout).

Existing branches must keep their random consumption order: the seeded
draws are pinned bit-identical by ``tests/data/sttc_surrogate_baselines.npz``.
Keep the generators here separate from the scalar ones in
``spike_functions.synthetic_spike_train``, which consume the rng
differently.
"""

from .core import (
    TARGET_BYTES,
    CircularShiftNull,
    ISIShuffleNull,
    NullConfig,
    NullModel,
    NullName,
    NullPrep,
    PoissonNull,
    SurrogateDraw,
    SurrogateStream,
    Trains,
    as_generator,
    as_null_model,
    multiset_permutations,
    null_prep,
    prepare_null,
    prepare_trains,
    support_from_prep,
    warn_limited_support,
)
from .glm import GLMFit, GLMNull, fit_glm, simulate_glm
from .jitter import AdaptiveDitherNull, IntervalJitterNull, JitterNull
from .joint_isi import JointISINull
from .operational import OperationalDitherNull, OperationalJointISINull
from .pattern import PatternJitterNull
from .population import PairRates, PopulationRate
from .significance import (
    CSMTail,
    SignificanceResult,
    csm_interval,
    sequential_mc_test,
    surrogate_p_value,
)

__all__ = [
    "CSMTail",
    "CircularShiftNull",
    "AdaptiveDitherNull",
    "GLMFit",
    "GLMNull",
    "ISIShuffleNull",
    "IntervalJitterNull",
    "JitterNull",
    "JointISINull",
    "NullConfig",
    "NullModel",
    "NullName",
    "NullPrep",
    "OperationalDitherNull",
    "OperationalJointISINull",
    "PairRates",
    "PatternJitterNull",
    "PoissonNull",
    "PopulationRate",
    "SignificanceResult",
    "SurrogateDraw",
    "SurrogateStream",
    "TARGET_BYTES",
    "Trains",
    "as_generator",
    "as_null_model",
    "csm_interval",
    "fit_glm",
    "multiset_permutations",
    "null_prep",
    "prepare_null",
    "prepare_trains",
    "sequential_mc_test",
    "simulate_glm",
    "support_from_prep",
    "surrogate_p_value",
    "warn_limited_support",
]
