import torch

def get_device() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[device] GPU: {name}")
        return "cuda"
    print("[device] No GPU — using CPU")
    return "cpu"

DEVICE = get_device()
