from ..errors import WorkflowError, require


def resolve_device(requested: str, extra: str) -> str:
    torch = require("torch", extra)
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    if requested == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if (requested == "cuda" and not cuda) or (requested == "mps" and not mps):
        raise WorkflowError("device_unavailable", f"PyTorch {requested} is unavailable")
    return requested
