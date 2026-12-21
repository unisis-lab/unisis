"""Native benchmark task construction."""

from ..errors import WorkflowError
from .base import TaskContract


def make_task(*, provider="libero", **options):
    if provider != "libero":
        raise WorkflowError("unsupported_adapter", f"Unsupported task: {provider}")
    from .libero import make_libero_task

    return make_libero_task(**options)


__all__ = ["TaskContract", "make_task"]
