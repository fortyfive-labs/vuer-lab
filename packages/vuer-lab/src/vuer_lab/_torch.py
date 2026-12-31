"""PyTorch, for the modules that train a policy or run a trained one."""

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise ModuleNotFoundError(
        "Training a policy, or running a trained one, needs PyTorch: "
        "pip install 'vuer-lab[train]'",
        name="torch",
    ) from None

__all__ = ["torch"]
