import torch

print("=" * 45)
print("       NEUROVISION HARDWARE CHECK")
print("=" * 45)

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)

    props = torch.cuda.get_device_properties(0)

    print("VRAM:", round(props.total_memory / 1024**3, 2), "GB")
    print("Compute capability:", props.major, props.minor)

    x = torch.rand(1000, 1000, device="cuda")
    y = torch.matmul(x, x)

    print("GPU calculation:", y.shape)
    print("GPU test: SUCCESS")
else:
    print("GPU not available. Using CPU.")
