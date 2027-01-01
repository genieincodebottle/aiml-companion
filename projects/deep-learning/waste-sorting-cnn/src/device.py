"""Choose the GPU when there is one, and prove that PyTorch can use it."""
import platform

import torch


def pick_device():
    """An NVIDIA GPU if PyTorch can see one, then an Apple GPU, then the CPU."""
    if torch.cuda.is_available():
        # is_available() can be True on a GPU that is too old for the installed PyTorch.
        try:
            torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")
            return torch.device("cuda")
        except RuntimeError as error:
            print(f"The GPU can't be used, so the CPU does the work. The reason is\n{error}\n")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device):
    """Print the versions and run one small sum on the device."""
    print(f"Python  {platform.python_version()}")
    print(f"PyTorch {torch.__version__}")
    print(f"Device  {device}")
    if device.type == "cuda":
        print(f"GPU     {torch.cuda.get_device_name(0)}")

    # A real calculation proves that the device works.
    numbers = torch.ones(1000, 1000, device=device)
    total = (numbers @ numbers).sum().item()
    print(f"Test    1000 x 1000 matrix multiplied on {numbers.device}, sum {total:,.0f}")
