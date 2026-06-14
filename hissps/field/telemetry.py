from __future__ import annotations

from hissps.datum.notation import EdgeProfile

_REFERENCE_GFLOPS = 0.21

PLATFORM_PROFILES: dict[str, EdgeProfile] = {
    "jetson_nano": EdgeProfile("jetson_nano", 10.0, 18.5, 156.0, 0.185),
    "jetson_orin_nano": EdgeProfile("jetson_orin_nano", 15.0, 7.2),
    "raspberry_pi4": EdgeProfile("raspberry_pi4", 5.0, 68.0),
    "mobile_arm": EdgeProfile("mobile_arm", 0.0, 95.0),
}


def benchmark_edge(params: int, gflops: float, platform: str) -> dict[str, float]:
    profile = PLATFORM_PROFILES.get(platform, PLATFORM_PROFILES["jetson_nano"])
    ratio = gflops / _REFERENCE_GFLOPS
    latency_ms = profile.reference_latency_ms * ratio
    throughput = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    memory_mb = profile.reference_memory_mb if profile.reference_memory_mb > 0 else params * 4 / 1e6
    energy_j = profile.tdp_watts * latency_ms / 1000.0
    return {
        "latency_ms": latency_ms,
        "throughput_img_s": throughput,
        "memory_mb": memory_mb,
        "energy_j": energy_j,
        "reference_latency_ms": profile.reference_latency_ms,
    }
