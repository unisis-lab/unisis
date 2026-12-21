"""Protocol-isolated remote policy bridges and shared action extraction.

Hosts:
- :mod:`unisis.policies.json_rpc`: lightweight ``unisis.json_policy`` JSON-over-gRPC
  client/server.
- :mod:`unisis.policies.lerobot_async`: legacy LeRobot 0.6.1 pickle-over-gRPC client
  bridge (runs inside ``profiles/lerobot-async``).
- :mod:`unisis.policies.output`: shared LeRobot action extraction helper.

For production ``unisis collect``, ``train``, and ``eval`` workflows
(``unisis.policy.v1`` typed gRPC), use :mod:`unisis.workflows.policies`.
"""

from __future__ import annotations

from .output import policy_action

__all__ = ["policy_action"]
