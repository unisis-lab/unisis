"""Exercise LeRobot 0.7 action/prediction outputs through Unisis adapters."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import numpy as np
import torch
from safetensors.torch import save_file

from unisis.policies.json_rpc import services_pb2
from unisis.policies.json_rpc.server import LeRobotAsyncInferenceServicer
from unisis.policies.output import policy_action
from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.lerobot import LeRobotPolicy, _load_weights


class PolicyOutputTests(unittest.TestCase):
    def output(self):
        return {
            "action": torch.arange(7, dtype=torch.float32).reshape(1, 7),
            "prediction": {"language": {"subtask": ["place the object"]}},
        }

    def test_official_converter_extracts_action_and_rejects_prediction_only(self):
        output = self.output()
        self.assertIs(policy_action(output), output["action"])
        self.assertIs(policy_action(output["action"]), output["action"])
        with self.assertRaises(ValueError):
            policy_action({"prediction": output["prediction"]})

    def test_workflow_postprocesses_only_the_control_action(self):
        policy = LeRobotPolicy.__new__(LeRobotPolicy)
        policy.torch = torch
        policy._noise = None
        policy.contract = SimpleNamespace(
            state_names=["state"], action_names=list(range(7)), cameras={}
        )
        policy.pre = lambda batch: batch
        output = self.output()
        policy.model = SimpleNamespace(select_action=lambda batch: output)
        policy.post = Mock(side_effect=lambda action: action * 2)
        actual = policy.act({"observation.state": np.zeros(1), "task": "place"})
        np.testing.assert_array_equal(actual, np.arange(7) * 2)
        self.assertIs(policy.post.call_args.args[0], output["action"])

    def test_json_server_serializes_postprocessed_action_without_prediction(self):
        output = self.output()
        for method in ("select_action", "forward"):
            with self.subTest(method=method):
                policy = SimpleNamespace(**{method: lambda batch: output})
                server = LeRobotAsyncInferenceServicer(
                    policy,
                    lambda obs: obs,
                    postprocess_action=lambda action: action + 2,
                )
                context = Mock()
                response = server.GetActions(services_pb2.Empty(), context)
                self.assertEqual(json.loads(response.data), (np.arange(7) + 2).tolist())
                context.set_code.assert_not_called()

    def test_json_server_rejects_prediction_without_action(self):
        server = LeRobotAsyncInferenceServicer(
            SimpleNamespace(select_action=lambda batch: {"prediction": {}}),
            lambda obs: obs,
        )
        context = Mock()
        with self.assertLogs("unisis.policies.json_rpc.server", level="ERROR"):
            response = server.GetActions(services_pb2.Empty(), context)
        self.assertFalse(response.data)
        context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)


class StrictPI05LoadingTests(unittest.TestCase):
    @staticmethod
    def memory_model():
        model = torch.nn.Module()
        model.config = SimpleNamespace(use_proprioceptive_memory=True)
        model.model = torch.nn.Module()
        model.model.proprio_history_proj = torch.nn.Linear(2, 1)

        def convert(weights):
            converted = {
                key if key.startswith("model.") else f"model.{key}": value
                for key, value in weights.items()
            }
            # Reproduce the upstream training conversion's missing-MEM fallback.
            for key, value in model.state_dict().items():
                converted.setdefault(key, value)
            return converted

        model._convert_openpi_state_dict = Mock(side_effect=convert)
        return model

    def test_missing_memory_parameters_fail_before_conversion_can_fill_them(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.safetensors"
            for prefix in ("", "model."):
                for missing in ("weight", "bias", "both"):
                    with self.subTest(prefix=prefix, missing=missing):
                        model = self.memory_model()
                        weights = {
                            f"{prefix}proprio_history_proj.weight": torch.ones(1, 2),
                            f"{prefix}proprio_history_proj.bias": torch.ones(1),
                        }
                        for parameter in ("weight", "bias"):
                            if missing in (parameter, "both"):
                                del weights[f"{prefix}proprio_history_proj.{parameter}"]
                        save_file(weights, checkpoint)
                        with self.assertRaises(WorkflowError) as error:
                            _load_weights(model, checkpoint)
                        self.assertEqual(error.exception.code, "invalid_checkpoint")
                        self.assertIn(
                            "Missing trained PI05 memory weights", str(error.exception)
                        )
                        model._convert_openpi_state_dict.assert_not_called()

    def test_complete_memory_weights_accept_native_and_openpi_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.safetensors"
            for prefix in ("", "model."):
                with self.subTest(prefix=prefix):
                    model = self.memory_model()
                    save_file(
                        {
                            f"{prefix}proprio_history_proj.weight": torch.tensor(
                                [[3.0, 4.0]]
                            ),
                            f"{prefix}proprio_history_proj.bias": torch.tensor([5.0]),
                        },
                        checkpoint,
                    )
                    _load_weights(model, checkpoint)
                    torch.testing.assert_close(
                        model.model.proprio_history_proj.weight,
                        torch.tensor([[3.0, 4.0]]),
                    )
                    torch.testing.assert_close(
                        model.model.proprio_history_proj.bias, torch.tensor([5.0])
                    )
                    model._convert_openpi_state_dict.assert_called_once()

    def test_official_conversion_precedes_strict_weight_validation(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.config = SimpleNamespace(use_proprioceptive_memory=False)
        model._convert_openpi_state_dict = Mock(side_effect=lambda state: state)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.safetensors"
            save_file({"weight": torch.tensor([[3.0, 4.0]])}, checkpoint)
            _load_weights(model, checkpoint)
            torch.testing.assert_close(model.weight, torch.tensor([[3.0, 4.0]]))
            model._convert_openpi_state_dict.assert_called_once()
            for weights in (
                {"other": torch.ones(1)},
                {"weight": torch.ones(1, 2), "extra": torch.ones(1)},
            ):
                with self.subTest(keys=list(weights)):
                    save_file(weights, checkpoint)
                    with self.assertRaises(WorkflowError) as error:
                        _load_weights(model, checkpoint)
                    self.assertEqual(error.exception.code, "invalid_checkpoint")


if __name__ == "__main__":
    unittest.main()
