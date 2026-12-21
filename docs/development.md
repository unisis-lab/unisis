# Development

[Back to README](../README.md)

## Repository layout

| Directory | Responsibility |
| --- | --- |
| `unisis/` | Python library and CLI |
| `examples/` | Runnable examples and their support files |
| `profiles/` | Isolated workflow environments and lockfiles |
| `assets/` | Robot and scene assets, maintained as a Git submodule |
| `AGENTS.md`, `skills/` | Architecture boundaries, agent setup and workflow instructions |

Within `unisis/`, `engine/` handles simulation backends and synchronization;
`scene/` manages scene loading and entities; `sensors/` and `teleop/` provide sensing
and control inputs. `synthesis/` handles task generation and execution,
`validation/` checks scene conditions, `policies/` provides protocol-isolated policy clients and servers, and `utils/` holds pure path and LLM configuration helpers. `workflows/` runs collection, training and evaluation.

## Output directories

| Path | Contents |
| --- | --- |
| `outputs/` | Recordings, images, videos and experiment runs |
| `outputs/datasets/` | Recorded datasets |
| `outputs/generated/` | Generated task code |
| `outputs/render_mesh_data/` | Mesh and texture cache, offline scenes and material overrides |
| `models/`, `logs/` | Local model files and policy outputs |

## Python development

Install the development tools, sort imports, format the code, and run the tests:

```bash
uv sync --extra dev
uv run ruff check unisis tests examples
uv run ruff format unisis tests
uv run python -m unittest discover -s tests
```

The test suite includes physics simulations. Newton tests require
`uv sync --extra dev --extra newton`. To run one test module:

```bash
uv run python -m unittest discover -s tests -p 'test_recording_contracts.py'
```

## Regenerate protobuf and gRPC bindings

After editing either `.proto` file, regenerate its Python bindings:

```bash
uv run python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. unisis/policies/json_rpc/services.proto
uv run python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. unisis/workflows/policies/proto/policy.proto
```
