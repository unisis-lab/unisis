# Policy runtime compatibility

## Model and controller contracts

Pretrained LeRobot compatibility includes the official model, checkpoint
pre/postprocessors, action extraction, and supported inference interface. Action
semantics, coordinate frames, units, camera orientation, state order, and timing
matter beyond tensor shape. Structured return types vary by installed version.
Strict checkpoint loading after official key conversion preserves parameter
coverage; a converter that initializes missing training parameters does not make
those parameters trained for inference.

A LIBERO checkpoint driven through simulation IK is an experimental transfer,
not native LIBERO OSC dynamics. Another engine's official OSC can also differ.
Actual controller identity belongs in policy contracts and run metadata; see
[Newton OSC constraints](../../unisis-simulation/references/newton-solvers.md#operational-space-policy-control).
Pinned weights, tokenizer, normalization assets, and processor revisions define
comparison inputs. An isolated worker can serve compatible episodes without
repeated large-model allocation on memory-constrained hosts.

## Physical failure experience

Loaded checkpoints and finite actions do not establish a correct adapter.
Trajectories distinguish perception, reaching, closure, lifting, and release
failures; native results help isolate transfer errors.

- Semantic site poses depend on source-asset forward kinematics. Importer
  recentering or fixed-link transforms can leave child getters in internal frames
  while root getters use authored frames. Placement predicates then receive the
  wrong coordinates despite plausible robot motion.
- The evaluator's complete goal expression, including referenced BDDL, defines
  success. Regex extraction of familiar predicates can drop negation or extra
  conditions. Native predicates and bounds remain part of the task contract.
- Position, velocity, and force commands may replace rather than compose with
  one another; a later force command can disable a servo. Target frequency,
  physics substeps, command integration, zero-command behavior, limits, and passive
  dynamics affect the actual controller. Configured gains alone do not establish
  active finger control during closure/lifting.
- PI05 simulation examples use the dedicated
  [LIBERO gripper controller](../../../examples/policies/libero_gripper.py);
  generic recorded-action replay has different semantics.
- Importer-time reset snapshots can predate adapter joint configuration. A valid
  baseline includes current joint state and targets through reset and settling,
  so subsequent physics does not follow stale targets.
- Equal arm joints with a persistent TCP offset can arise from different hand,
  finger, or collision-pad geometry. Changing the reported TCP alone does not
  align the physical grasp point or establish source-robot equivalence.
- Newton/Steel full effort limiting uses `rows`. Passive damping, armature, and
  dry friction are separate properties; CPU lacks dry joint friction and the
  example records zero finger frictionloss. Robot gravity compensation leaves
  scene objects dynamic under gravity.

## Visual and dynamics fidelity

MJCF primitive materials can be lost even when mesh textures load. Texture
coordinates and actual RGB are part of visual fidelity; visual repair must retain
the intended collision geometry. Compiled native-scene masses, centers of mass,
and inertias can differ from standalone object XML because parent compiler defaults
exclude visual geometry from inertia. Collision-group remapping can change inertia
selection even when collision shapes match.

Newton's camera wrapper does not import MJCF lights. An explicit directional
light changes rendering configuration; it does not reconstruct native illumination.
RGB changes with unchanged depth, shape IDs, and body poses help isolate lighting.
Brighter images alone do not establish better policy input or justify a default
change without controlled live-policy evidence.

Fixed action prefixes isolate contact/control changes but are not closed-loop
policy rollouts. A source prefix must reproduce its saved states for replay to be
meaningful. Later actions chosen after a failed grasp belong to that trajectory;
replaying them elsewhere is not a new policy attempt. At physics-substep scale,
an open finger may strike an object's top before closure. Pre-contact tracking
and post-contact motion distinguish this from gripper gain or friction failures.

## Numerical and sampling experience

Identical initial state, images, checkpoint, processors, precision, configuration,
and execution horizon define numerical comparisons. First-action differences
precede physical feedback and are easier to attribute than final task outcomes.
The same seed does not guarantee identical tensors across PyTorch versions or
devices. Sampling operation, shape, dtype, and device all matter. Identical noise,
preprocessed inputs, and full action chunks separate sampling differences from
computation; fixed noise can still leave numerical differences.

PI05 supports `select_action(..., noise=...)`. Explicit CPU noise has these
invariants:

- A dedicated generator prevents unrelated global RNG use from advancing the
  policy stream; distribution and dtype remain part of the contract.
- One draw corresponds to an executed action chunk in the official
  `n_action_steps` queue. Denoising and queue behavior remain owned by the policy.
- Queue and sampling schedule reset together. An explicit seed rewinds the
  generator; a seedless reset may continue the stream.
- Effective noise source/seed and chunk hashes identify inputs without copying
  weights or exposing credentials. Remote dynamic metadata reflects the current
  session, not only worker startup; runtime/lock and session identities matter.

`options.noise_device` selects `cpu` or native `policy` sampling. Defaults belong
to the current implementation/example. CPU sampling reduces device-specific RNG
differences, without promising bitwise portability across future versions.

## Evaluation outcomes

Loading, finite output, physical completion, and success rate are distinct.
Placement inside a region while still holding the object is weaker than released,
stable placement; the selected task criterion decides success. Preselected seeds
and retained failures prevent favorable-case selection from becoming a claimed
success rate.

Native initial-state indices, simulator/reset seeds, and policy-noise seeds are
independent. Different native indices can encode only small pose perturbations;
source descriptors and scene hashes identify actual inputs. Fresh per-scene/seed
outputs avoid old success reports surviving interrupted overwrites.

`examples.policies.pi05_batch` reuses one worker, retains task timeouts, and aborts
on runtime errors without replaying stateful inference. Its supported task contract
is explicit. Cross-task exports depend on the native task name, native instruction,
and complete BDDL source, not similar template filenames or paraphrases. Declared
BDDL regions identify placement receivers; entity-name prefixes do not. Rigid
placement runners exclude compound/articulated goals. The native counterpart is
`examples.policies.pi05_libero_batch`; shared parser/contract helpers must remain
importable without simulation backend packages.

Native success may terminate a wrapper before release. First benchmark-success
tick and stricter placement completion are different outcomes. Continuation via
the official lower-level API preserves native reset, controller, predicate, and
physics horizon with advancing time and no auto-reset. Clearing a done flag alone
or globally changing termination does not establish equivalent evaluation. The
same release/stability rule across engines remains distinct from published
benchmark success.

Shorter execution horizons alter replanning and trajectories; they are control
configuration changes rather than numerical-equivalence fixes. Matched scene/seed
outcomes and failure phases reveal differences hidden by equal success totals.
When controller and renderer differ too, results describe the full adaptation,
not an isolated engine/solver effect.

Persistent workers require policy reset each episode. Genesis scene closure leaves
the global runtime initialized, so a subsequent `gs.init(seed=...)` can be skipped.
Distinct simulator seeds require owned-runtime destruction/reinitialization without
destroying another caller's active scenes.

Current commands are in the [policy examples](../../../examples/policies/README.md)
and [native workflow guide](../../../docs/workflows/README.md). Simulation-transfer
results and native benchmark results describe different capabilities.
