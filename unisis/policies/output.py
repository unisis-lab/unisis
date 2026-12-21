"""Extract control actions from LeRobot's optional prediction-bearing output."""


def policy_action(output):
    """Keep prediction metadata out of checkpoint action postprocessors.

    Numeric outputs from existing policy clients pass through unchanged. LeRobot
    0.7's PolicyOutput dictionaries are validated by its official converters.
    """
    if isinstance(output, dict):
        from lerobot.processor import (
            policy_output_to_transition,
            transition_to_policy_action,
        )

        return transition_to_policy_action(policy_output_to_transition(output))
    return output
