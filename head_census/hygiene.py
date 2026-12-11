"""Hardware and filesystem hygiene guards for Theseus (repo: head-census).

Hard rules enforced at runtime:
1. All Hugging Face caches (models, datasets, hub) MUST live on ``/mnt/backup/``
   (default: ``/mnt/backup/models/census-hf``), never on ``/`` or ``/mnt/restricted``.
2. When running on CUDA, ``CUDA_VISIBLE_DEVICES`` MUST pin an approved GPU by UUID
   (primary RTX 4090 or optional leased 3090_A), NEVER bare index and NEVER 3090_B.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

DEFAULT_HF_HOME = Path("/mnt/backup/models/census-hf")
ALLOWED_BACKUP_PREFIX = "/mnt/backup/"

RTX_4090_UUID = "GPU-PRIMARY-4090-UUID"
RTX_3090_A_UUID = "GPU-SECONDARY-3090A-UUID"
FORBIDDEN_3090_B_UUID = "GPU-RESERVED-3090B-UUID"


def enforce_hf_home(hf_home: str | Path | None = None) -> Path:
    """Configure and validate HF cache environment variables under ``/mnt/backup/``."""
    raw = Path(hf_home) if hf_home is not None else Path(os.environ.get("HF_HOME", DEFAULT_HF_HOME))
    resolved = raw.expanduser().resolve()
    if not str(resolved).startswith(ALLOWED_BACKUP_PREFIX):
        raise RuntimeError(
            f"HF_HOME must reside under {ALLOWED_BACKUP_PREFIX!r} to protect '/' and "
            f"'/mnt/restricted', got {str(resolved)!r}"
        )
    resolved.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(resolved)
    os.environ["HF_HUB_CACHE"] = str(resolved / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(resolved / "datasets")
    return resolved


def resolve_4090_device(*, allow_cpu: bool = False):
    """Return ``torch.device('cuda:0')`` verified to be the RTX 4090 pinned by UUID."""
    import torch

    if not torch.cuda.is_available():
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError(
            f"CUDA is not available; run with CUDA_VISIBLE_DEVICES={RTX_4090_UUID} on the RTX 4090."
        )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_B_UUID in visible:
        raise RuntimeError(f"Refusing to touch forbidden GPU 3090_B ({FORBIDDEN_3090_B_UUID}).")
    if visible != RTX_4090_UUID:
        raise RuntimeError(
            f"Refusing to touch CUDA unless CUDA_VISIBLE_DEVICES={RTX_4090_UUID!r} "
            f"(RTX 4090 UUID, never bare index); got {visible!r}."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device (RTX 4090), saw {torch.cuda.device_count()}."
        )
    name = torch.cuda.get_device_name(0)
    if "4090" not in name:
        raise RuntimeError(f"Visible GPU 0 is {name!r}, expected NVIDIA GeForce RTX 4090.")
    return torch.device("cuda:0")
