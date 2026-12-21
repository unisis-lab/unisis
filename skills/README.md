# Project skills

These skills help coding agents install Unisis and run simulation and experiment
workflows. Each `SKILL.md` records applicable outcomes, technical constraints, and
reusable experience. Detailed guides are in `docs/`, and runnable examples are in `examples/`.

| Skill | Use for |
| --- | --- |
| [unisis-setup](unisis-setup/SKILL.md) | Installing, upgrading or diagnosing environments, dependency compatibility, assets and renderer setup |
| [unisis-scene](unisis-scene/SKILL.md) | Scene asset/robot catalogs, world-space cameras, physics check gates, and api/agent scene build-repair workflows |
| [unisis-simulation](unisis-simulation/SKILL.md) | Simulation execution, Newton solver integration/comparison, scenes, teleoperation and recording |
| [unisis-synthesis](unisis-synthesis/SKILL.md) | Scene validation bundles, three-layer task synthesis agents, primitive specs and named LLM profiles |
| [unisis-workflows](unisis-workflows/SKILL.md) | LeRobot/PI05 runtime compatibility, Newton/Genesis policy transfer, native LIBERO evaluation/collection and SmolVLA fine-tuning |

To use a skill, ask the agent to read its `skills/<name>/SKILL.md` in this checkout
and perform your task. This explicit path also works when an agent does not list
the repository's skills. For example:

```text
Read skills/unisis-simulation/SKILL.md and run the five-cube example on MuJoCo,
headless, for 30 steps using the existing environment.
```

Choose the skill that matches your task. You do not need to repeat setup for a
working environment or launch a simulation for every source-code edit.
The `unisis-workflows` skill distinguishes native LIBERO workflows from PI05's
experimental Newton/Genesis transfer. For synthesis training or legacy LeRobot
AsyncInference serving, see the [example index](../examples/README.md).

## Maintaining skills

Skills record results and reusable experience, not execution processes. This
applies to both `SKILL.md` and supporting references. Useful content includes
capability boundaries, interface contracts, acceptance evidence, and established
failure causes. Procedural guides and runnable commands belong in `docs/` and
`examples/`; skills link to them rather than duplicating step-by-step instructions.

Keep new skills focused on a distinct capability. Omit task histories, progress
reports, individual run logs, and prescribed “first / then / finally” sequences.
A result belongs in a skill when it supports a reusable conclusion, with its
conditions and limitations, rather than merely documenting a completed run.
Unresolved hypotheses are not established experience.

When moving a skill, its inbound links and relative documentation links must
remain valid.
