"""Device detection utility."""
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("[device] No GPU — using CPU")
    return torch.device("cpu")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_INFO = None