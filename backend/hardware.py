from __future__ import annotations

from dataclasses import asdict, dataclass
import platform
import time

import psutil


@dataclass
class HardwareInfo:
    gpu_name: str
    vram_total_gb: float
    cuda_available: bool
    cuda_version: str
    system_ram_total_gb: float
    system_ram_available_gb: float
    platform: str

    def to_dict(self) -> dict:
        return asdict(self)


def detect_hardware() -> HardwareInfo:
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_total = props.total_memory / (1024**3)
            cuda_version = str(torch.version.cuda or "unknown")
        else:
            gpu_name = "No CUDA GPU detected"
            vram_total = 0.0
            cuda_version = "unavailable"
    except Exception:
        cuda_available = False
        gpu_name = "PyTorch unavailable"
        vram_total = 0.0
        cuda_version = "unavailable"

    memory = psutil.virtual_memory()
    return HardwareInfo(
        gpu_name=gpu_name,
        vram_total_gb=round(vram_total, 2),
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        system_ram_total_gb=round(memory.total / (1024**3), 2),
        system_ram_available_gb=round(memory.available / (1024**3), 2),
        platform=platform.platform(),
    )


class ResourceMeter:
    def __enter__(self):
        import torch

        self.started = time.perf_counter()
        self.ram_started = psutil.Process().memory_info().rss
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        return self

    def __exit__(self, exc_type, exc, traceback):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_allocated_gb = torch.cuda.max_memory_allocated() / (1024**3)
            self.peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
        else:
            self.peak_allocated_gb = 0.0
            self.peak_reserved_gb = 0.0
        self.elapsed_seconds = time.perf_counter() - self.started
        self.ram_finished = psutil.Process().memory_info().rss
        self.process_ram_gb = self.ram_finished / (1024**3)
        self.process_ram_delta_gb = (self.ram_finished - self.ram_started) / (1024**3)

    def report(self) -> dict:
        return {
            "generation_seconds": round(self.elapsed_seconds, 2),
            "peak_vram_allocated_gb": round(self.peak_allocated_gb, 2),
            "peak_vram_reserved_gb": round(self.peak_reserved_gb, 2),
            "process_ram_gb": round(self.process_ram_gb, 2),
            "process_ram_delta_gb": round(self.process_ram_delta_gb, 2),
        }
