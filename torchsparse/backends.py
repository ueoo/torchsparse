import torch


def init():
    global benchmark, allow_tf32, allow_fp16, device_capability, hash_rsv_ratio
    benchmark = False
    is_hip = getattr(torch.version, "hip", None) is not None
    device_capability = 0

    # On ROCm/HIP, torch.cuda.* exists but CUDA-specific capability queries may be absent or meaningless.
    if not is_hip and torch.cuda.is_available():
        try:
            dc = torch.cuda.get_device_capability()
            device_capability = dc[0] * 100 + dc[1] * 10
        except Exception:
            device_capability = 0

    allow_tf32 = (not is_hip) and device_capability >= 800
    # Conservative default: allow fp16 paths when running on GPU (CUDA or HIP).
    allow_fp16 = torch.cuda.is_available()
    hash_rsv_ratio = 2  # default value, reserve 2x ( 2 * original_point_number) space for downsampling
