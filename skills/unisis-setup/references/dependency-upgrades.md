# Dependency compatibility

## Runtime boundaries

The root environment can simulate while `profiles/pi05` provides inference in a
separate process. Native LIBERO, training, and legacy serving can use other
profiles. A root upgrade does not upgrade those workers. Each manifest, lock,
installed version, and executable identifies a separate compatibility boundary.

Coupled constraints include:

- PyTorch, torchvision, torchcodec, and the installed video decoder.
- Newton, Warp, MuJoCo, and MuJoCo-Warp, including extras and version bounds.
- LeRobot policy, processors, and serving protocol. Similar package or command
  names do not imply wire compatibility.

Installed signatures and matching versioned upstream documentation are more
reliable than latest-version examples for experimental APIs. Existing pins may
encode real constraints, but do not prove all newer versions are incompatible.
An isolated legacy profile avoids downgrading unrelated environments.

## Successful upgrade evidence

A compatible upgrade has consistent selected constraints and locks, installed
versions satisfying package requirements, and behavior at the changed boundary.
Unrelated extras and usable caches remain part of the existing environment;
a narrower synchronization can accidentally remove them.

Imports alone miss SDK serialization/streaming errors, solver stepping changes,
and codec decoding failures. Local HTTP fixtures establish API transport behavior,
not live model-service readiness. Targeted package upgrades limit unrelated lock
changes; commands are documented in the [setup guide](../../../docs/getting-started.md).

## Regression experience

Checkpoint/processor revisions, initial observations, control mapping, and task
criteria define a meaningful baseline. API errors, numerical or random trajectory
changes, and physical task failures have different causes. A single stochastic
failure does not establish general version incompatibility; see
[policy runtime experience](../../unisis-workflows/references/policy-runtime-compatibility.md).

A temporary pin can protect a working capability, but does not satisfy a request
to adapt to the newer runtime. That outcome requires a supported API/configuration
fix with behavioral evidence. A changed backend, checkpoint, or success rule
answers a different compatibility question.
