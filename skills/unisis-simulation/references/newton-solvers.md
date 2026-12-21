# Newton solver compatibility

## Abstraction and capability boundaries

Newton and PhysX are engines/frameworks. XPBD is a constraint-solving algorithm;
Newton's `SolverXPBD` and `SolverSteel` are solver implementations. Steel versus
PhysX compares complete configurations, not two solvers inside Newton.

Experimental APIs depend on the installed Newton version. A solver included in
Newton needs no separate engine package. CPU/CUDA support, PyTorch MPS, and browser
WebGPU are different execution paths. Steel targets articulated rigid bodies and
contact; it does not cover XPBD particle/deformable features. CPU can lack options
available on CUDA. Unsupported options warrant explicit errors, not silent fallback.

The public `newton_solver` and `steel_options` interface is documented in the
[example index](../../../examples/README.md#newton-solvers). Explicit selection
means that solver or an explanation of incompatibility. Default recommendations
are workload-specific, not consequences of release age.

## State and lifecycle experience

The constructor alone does not define integration correctness; entity state writes
and `unisis/engine/newton_engine.py` also own important invariants:

- Required custom attributes exist before model import/finalization.
- Collision pipelines, contact matching, and capacities are solver-specific.
  Warm-start requires persistent matching. Finite output with dropped constraint
  rows is not a valid solve.
- Steel integrates generalized joint state. XPBD post-step inverse-kinematics
  reconstruction can overwrite that state.
- Reset, teleport, velocity changes, recovery, external state writes, and joint
  property changes can invalidate cached dynamics.
- A reset baseline includes post-build robot configuration, state, targets, and
  position/force modes. The next physics step can expose stale targets or disabled
  drives. Restored position modes use current gains; restored force commands obey
  current effort limits, including changes made after the baseline.
- Steel full drive effort limiting requires `drive_mode="rows"`. CPU lacks dry
  joint friction. Passive damping differs from drive velocity feedback. Robot
  gravity compensation must not remove gravity from task objects.
- Fixed-joint collapse, link remapping, and self-collision defaults can change
  solver behavior. Temporary builders can alter gravity/contact gap even with
  correct mesh poses; asset imports can overwrite explicit scene gravity.
- Tiny rigid-body success does not establish robot-scale constraint capacity,
  articulation topology, drive gains, or limit behavior.

## Comparison evidence

Correct behavior includes contact/resting state, joint tracking and limits,
reset/teleport, and relevant camera outputs, with the intended solver, finite
state, and adequate constraint capacity. Construction or stepping alone proves
less than correct robot behavior.

Comparable performance results share imported structure, masses/inertias,
collision geometry, initial state, targets, gains, and timestep. Equal iteration
counts do not imply equal accuracy. Throughput excludes build/JIT and is sensitive
to task warm-up, execution order, and competing workloads; correctness metrics
remain separate.

CPU microbenchmarks do not establish CUDA throughput, general fidelity, or
manipulation success. Robot-wide defaults need representative grasping/contact
evidence; other workloads may remain better served by other solvers.

## Operational-space policy control

Newton provides `ControllerOperationalSpace`. Its TCP site exists before model
finalization, its joint selection covers the arm, and its state buffers must match
the current solver swap. Gripper control stays independent and force output obeys
actuator limits. Body compensation plus controller gravity feed-forward applies
gravity compensation twice.

An OSC class name does not prove source-checkpoint controller equivalence.
Orientation error, translation/rotation inertia decoupling, nullspace projection,
Coriolis compensation, and torque clipping affect behavior. Free-space tracking,
contact response, and live policy performance are distinct evidence; none is
established by constructor compatibility alone.
