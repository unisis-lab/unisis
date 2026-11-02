# Development

[Back to README](../README.md)

Install development tools and format changes before committing:

```bash
uv sync --extra dev
uv run ruff check --select I --fix .
uv run ruff format
```

Review the diff and stage the intended files explicitly. Run the relevant examples
to verify changes; simulation, hardware and model examples require their own dependencies.
See [example coverage](../examples/VALIDATION.md) for recorded checks and limits.

## Regenerate protobuf and gRPC bindings

```bash
uv run python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. unisis/transport/services.proto
```
