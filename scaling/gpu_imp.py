"""Hardware preset catalog used by the scaling experiments."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

if __package__ in {None, ""}:
    from scaling.gpu import GPU
    from scaling.util import KI, MI
else:
    from .gpu import GPU
    from .util import KI, MI

DEFAULT_BITWIDTH = 16
DEFAULT_MATMUL_LATENCY_S = 4.5e-6
DEFAULT_NETWORK_LATENCY_S = 1.125e-6
DEFAULT_UTILIZATION = 0.55
REGISTER_BYTES_PER_BLOCK = 64 * KI
TWO_LEVEL_LATENCIES = (DEFAULT_NETWORK_LATENCY_S, DEFAULT_NETWORK_LATENCY_S)

TPU_FLOP_PER_CLOCK = {32: 1, 16: 16, 8: 32}
VOLTA_FLOP_PER_CLOCK = {32: 1, 16: 8}
AMPERE_FLOP_PER_CLOCK = {32: 1, 16: 16, 8: 32}
HOPPER_FLOP_PER_CLOCK = {32: 2, 16: 32, 8: 64}

TPU_NETWORK_BPS = (4e11, 5e10)
V100_NETWORK_BPS = (3e11, 1.25e10)
A100_NETWORK_BPS = (6e11, 5e10)
H100_NETWORK_BPS = (9e11, 1e11)
B100_NETWORK_BPS = (18e11, 2e11)


def _gpu(base=None, /, **overrides) -> GPU:
    spec = {}
    if base is not None:
        spec.update(base)
    spec.update(overrides)
    return GPU(**spec)


def _scale_sequence(values, factor):
    return tuple(value * factor for value in values)


def _scaled_gpu(
    base: GPU,
    *,
    name=None,
    num_sms=1.0,
    l2_Bps=1.0,
    l2_bytes=1.0,
    global_Bps=1.0,
    memory_bytes=1.0,
    latency_per_matmul_seconds=1.0,
    network_bandwidths_per_level_Bps=None,
    network_latency_per_level_seconds=None,
    chip_area=1.0,
    static_power=1.0,
    dynamic_power=1.0,
    effective_utilization=None,
    level_sizes=None,
):
    if network_bandwidths_per_level_Bps is None:
        bandwidths = base.network_bandwidths_per_level_Bps
    elif isinstance(network_bandwidths_per_level_Bps, (int, float)):
        bandwidths = _scale_sequence(
            base.network_bandwidths_per_level_Bps,
            network_bandwidths_per_level_Bps,
        )
    else:
        bandwidths = tuple(network_bandwidths_per_level_Bps)

    if network_latency_per_level_seconds is None:
        latencies = base.network_latency_per_level_seconds
    elif isinstance(network_latency_per_level_seconds, (int, float)):
        latencies = _scale_sequence(
            base.network_latency_per_level_seconds,
            network_latency_per_level_seconds,
        )
    else:
        latencies = tuple(network_latency_per_level_seconds)

    return base.copy_with(
        name=base.name if name is None else name,
        num_sms=base.num_sms * num_sms,
        l2_Bps=base.l2_Bps * l2_Bps,
        l2_bytes=base.l2_bytes * l2_bytes,
        global_Bps=base.global_Bps * global_Bps,
        memory_bytes=base.memory_bytes * memory_bytes,
        latency_per_matmul_seconds=(
            base.latency_per_matmul_seconds * latency_per_matmul_seconds
        ),
        network_bandwidths_per_level_Bps=bandwidths,
        network_latency_per_level_seconds=latencies,
        chip_area=base.chip_area * chip_area,
        static_power=base.static_power * static_power,
        dynamic_power=base.dynamic_power * dynamic_power,
        effective_utilization=(
            base.effective_utilization
            if effective_utilization is None
            else effective_utilization
        ),
        level_sizes=base.level_sizes if level_sizes is None else tuple(level_sizes),
    )


# Base accelerator families.
_TPU_COMMON = {
    "bitwidth": DEFAULT_BITWIDTH,
    "flop_per_clock_per_thread": TPU_FLOP_PER_CLOCK,
    "register_bytes_per_processing_block": REGISTER_BYTES_PER_BLOCK,
    "l2_Bps": 5603e9,
    "l2_bytes": 40 * MI,
    "global_Bps": 1555e9,
    "max_clock_Hz": 1410e6,
    "effective_utilization": DEFAULT_UTILIZATION,
    "distributed_shared_memory": False,
    "latency_per_matmul_seconds": DEFAULT_MATMUL_LATENCY_S,
    "network_bandwidths_per_level_Bps": TPU_NETWORK_BPS,
    "network_latency_per_level_seconds": TWO_LEVEL_LATENCIES,
    "level_sizes": (4,),
    "technology": 7,
    "hbm_type": 22,
}

_HOPPER_COMMON = {
    "bitwidth": DEFAULT_BITWIDTH,
    "flop_per_clock_per_thread": HOPPER_FLOP_PER_CLOCK,
    "register_bytes_per_processing_block": REGISTER_BYTES_PER_BLOCK,
    "effective_utilization": DEFAULT_UTILIZATION,
    "distributed_shared_memory": True,
    "latency_per_matmul_seconds": DEFAULT_MATMUL_LATENCY_S,
    "hbm_type": 3,
}

TPUv4 = _gpu(
    _TPU_COMMON,
    name="TPUv4",
    num_sms=95,
    memory_bytes=32e9,
    chip_area=600,
    static_power=100,
    dynamic_power=60,
    data_center=117,
    CPU=210,
    itself=366,
)

TPUv5p = _gpu(
    _TPU_COMMON,
    name="TPUv5p",
    num_sms=158,
    memory_bytes=96e9,
    chip_area=959,
    static_power=120,
    dynamic_power=65,
    data_center=218,
    CPU=299,
    itself=585,
)

V100_SXM2 = _gpu(
    name="V100 SXM",
    bitwidth=DEFAULT_BITWIDTH,
    flop_per_clock_per_thread=VOLTA_FLOP_PER_CLOCK,
    register_bytes_per_processing_block=REGISTER_BYTES_PER_BLOCK,
    num_sms=80,
    l2_Bps=2155e9,
    l2_bytes=6 * MI,
    global_Bps=900e9,
    max_clock_Hz=1533e6,
    effective_utilization=DEFAULT_UTILIZATION,
    distributed_shared_memory=False,
    memory_bytes=3.2e10,
    latency_per_matmul_seconds=DEFAULT_MATMUL_LATENCY_S,
    network_bandwidths_per_level_Bps=V100_NETWORK_BPS,
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
    level_sizes=(8,),
    technology=12,
    chip_area=815,
    static_power=190,
    dynamic_power=100,
    hbm_type=2,
)

A100 = _gpu(
    name="A100 SXM",
    bitwidth=DEFAULT_BITWIDTH,
    flop_per_clock_per_thread=AMPERE_FLOP_PER_CLOCK,
    register_bytes_per_processing_block=REGISTER_BYTES_PER_BLOCK,
    num_sms=108,
    l2_Bps=5603e9,
    l2_bytes=40 * MI,
    global_Bps=1555e9,
    max_clock_Hz=1410e6,
    effective_utilization=DEFAULT_UTILIZATION,
    distributed_shared_memory=False,
    memory_bytes=4e10,
    latency_per_matmul_seconds=DEFAULT_MATMUL_LATENCY_S,
    network_bandwidths_per_level_Bps=A100_NETWORK_BPS,
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
    level_sizes=(8,),
    technology=7,
    chip_area=826,
    static_power=240,
    dynamic_power=130,
    hbm_type=22,
    data_center=117,
    CPU=210,
    itself=366,
)

H100_PCIe = _gpu(
    _HOPPER_COMMON,
    name="H100 PCIe",
    num_sms=114,
    l2_Bps=5563e9,
    l2_bytes=50 * MI,
    global_Bps=2039e9,
    max_clock_Hz=1620e6,
    memory_bytes=8e10,
    network_bandwidths_per_level_Bps=H100_NETWORK_BPS,
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
    level_sizes=(8,),
    technology=5,
    chip_area=814,
    static_power=500,
    dynamic_power=180,
)

H100_SXM5 = _gpu(
    _HOPPER_COMMON,
    name="H100 SXM",
    num_sms=132,
    l2_Bps=6441e9,
    l2_bytes=50 * MI,
    global_Bps=3352e9,
    max_clock_Hz=1830e6,
    memory_bytes=8e10,
    network_bandwidths_per_level_Bps=H100_NETWORK_BPS,
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
    level_sizes=(8,),
    technology=5,
    chip_area=814,
    static_power=280,
    dynamic_power=170,
)

H100_SXM5_a = H100_SXM5.copy_with(static_power=200, dynamic_power=500)

H800_SXM5 = H100_SXM5.copy_with(
    name="H800 SXM",
    global_Bps=2000e9,
    max_clock_Hz=1830e6 * 0.76,
)

H100_SXM5_Scaled = H100_SXM5.copy_with(
    name="H100 SXM Scaled",
    l2_Bps=10 * H100_SXM5.l2_Bps,
    global_Bps=10 * H100_SXM5.global_Bps,
    latency_per_matmul_seconds=H100_SXM5.latency_per_matmul_seconds / 10,
    network_bandwidths_per_level_Bps=_scale_sequence(
        H100_SXM5.network_bandwidths_per_level_Bps,
        10,
    ),
    network_latency_per_level_seconds=(5e-7, 5e-7),
    static_power=500,
    dynamic_power=200,
)

B100_SXM5 = _gpu(
    _HOPPER_COMMON,
    name="B100 SXM",
    num_sms=264,
    l2_Bps=2 * 6441e9,
    l2_bytes=100 * MI,
    global_Bps=8200e9,
    max_clock_Hz=1830e6,
    memory_bytes=1.92e11,
    network_bandwidths_per_level_Bps=B100_NETWORK_BPS,
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
    level_sizes=(8,),
    technology=4,
    chip_area=1600,
    static_power=300,
    dynamic_power=200,
)

B100_SXM5_a = B100_SXM5.copy_with(static_power=0)


# Projected B100 hardware variants.
B100_SXM5_projected = _scaled_gpu(
    B100_SXM5,
    num_sms=1.3**5,
    l2_Bps=1.4**5,
    l2_bytes=1.4**5,
    global_Bps=1.25**5,
    memory_bytes=1.24**5,
    network_bandwidths_per_level_Bps=(18e11 * (1.11**5), 2e11),
    chip_area=1.05**5,
    static_power=1.03**5,
    dynamic_power=1.03**5,
)

B100_SXM5_projected2 = _scaled_gpu(
    B100_SXM5,
    num_sms=1.3**5,
    l2_Bps=1.4**5,
    l2_bytes=1.4**5,
    global_Bps=1.25**5,
    memory_bytes=1.24**5,
    network_bandwidths_per_level_Bps=(18e11 * (1.11**5), 2e11),
    chip_area=(1.05 * 1.45) ** 5,
    static_power=1.03**5,
    dynamic_power=1.03**5,
)

B100_SXM5_projected_agg = _scaled_gpu(
    B100_SXM5,
    num_sms=1.3**10,
    l2_Bps=1.4**10,
    l2_bytes=1.4**10,
    global_Bps=1.25**10,
    memory_bytes=1.24**10,
    network_bandwidths_per_level_Bps=(18e11 * (1.11**10), 2e11),
    chip_area=1.05**10,
    static_power=1.03**10,
    dynamic_power=1.03**10,
)

B100_SXM5_projected_agg2 = _scaled_gpu(
    B100_SXM5,
    num_sms=1.3**10,
    l2_Bps=1.4**10,
    l2_bytes=1.4**10,
    global_Bps=1.25**10,
    memory_bytes=1.24**10,
    network_bandwidths_per_level_Bps=(18e11 * (1.11**10), 2e11),
    chip_area=(1.05 * 1.45) ** 10,
    static_power=1.03**10,
    dynamic_power=1.03**10,
)

B100_SXM5_algorithm = _scaled_gpu(
    B100_SXM5,
    num_sms=1.5,
    l2_Bps=1.5,
    l2_bytes=1.5,
    global_Bps=1.5,
    memory_bytes=1.5,
)

B100_SXM5_mem = _scaled_gpu(
    B100_SXM5,
    num_sms=2,
    l2_Bps=2,
    l2_bytes=2,
    global_Bps=2,
    memory_bytes=2,
)

B100_SXM5_allone = _scaled_gpu(
    B100_SXM5,
    num_sms=(1.3**4) * 2,
    l2_Bps=(1.4**4) * 2,
    l2_bytes=(1.4**4) * 2,
    global_Bps=(1.25**4) * 2,
    memory_bytes=2 * (1.25**4),
    network_bandwidths_per_level_Bps=(36e11, 4e11),
    chip_area=1.05**4,
    static_power=1.03**4,
    dynamic_power=1.03**4,
)


# Network thought experiments.
H100_SXM5_Superpod = H100_SXM5.copy_with(
    name="H100 SXM Superpod",
    network_bandwidths_per_level_Bps=(9e11, 4.5e11, 1e11),
    network_latency_per_level_seconds=(
        DEFAULT_NETWORK_LATENCY_S,
        DEFAULT_NETWORK_LATENCY_S,
        DEFAULT_NETWORK_LATENCY_S,
    ),
    level_sizes=(8, 32),
)

H100_SXM5_Low_Latency = H100_SXM5.copy_with(
    name="H100 SXM Low Latency",
    latency_per_matmul_seconds=H100_SXM5.latency_per_matmul_seconds / 10,
    network_latency_per_level_seconds=tuple(
        latency / 10 for latency in H100_SXM5.network_latency_per_level_seconds
    ),
)

H100_SXM5_Superpod_Low_Latency = H100_SXM5_Low_Latency.copy_with(
    name="H100 SXM Superpod ZL",
    level_sizes=(256,),
)

H100_SXM5_Global_NVLink = H100_SXM5.copy_with(
    name="H100 SXM Global NVLink",
    network_bandwidths_per_level_Bps=(9e11, 9e11),
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
)

B100_SXM5_Global_NVLink = B100_SXM5.copy_with(
    name="B100 SXM Global NVLink",
    network_bandwidths_per_level_Bps=(18e11, 18e11),
    network_latency_per_level_seconds=TWO_LEVEL_LATENCIES,
)

H100_SXM5_Global_NVLink_Low_Latency = H100_SXM5.copy_with(
    name="H100 SXM Global NVLink and LL",
    latency_per_matmul_seconds=H100_SXM5.latency_per_matmul_seconds / 10,
    network_bandwidths_per_level_Bps=(9e11, 9e11),
    network_latency_per_level_seconds=(
        DEFAULT_NETWORK_LATENCY_S / 10,
        DEFAULT_NETWORK_LATENCY_S / 10,
    ),
)

B100_SXM5_Global_NVLink_Low_Latency = B100_SXM5.copy_with(
    effective_utilization=0.6,
    latency_per_matmul_seconds=4.5e-11,
    network_bandwidths_per_level_Bps=(18e32, 20e20),
    network_latency_per_level_seconds=(1.125e-11, 1.125e-11),
    level_sizes=(1024,),
)

H100_SXM5_Infinite_Network_Low_Latency = H100_SXM5_Global_NVLink_Low_Latency.copy_with(
    name="H100 SXM Infinite Network and LL",
    network_bandwidths_per_level_Bps=(np.inf, np.inf),
)

B100_SXM5_Infinite_Network_Low_Latency = B100_SXM5_Global_NVLink_Low_Latency.copy_with(
    name="B100 SXM Infinite Network and LL",
    network_bandwidths_per_level_Bps=(np.inf, np.inf),
)

H100_SXM5_Superpod_Singleton = _scaled_gpu(
    H100_SXM5,
    name="H100 SXM Superpod Singleton",
    num_sms=256,
    l2_Bps=256,
    global_Bps=256,
    memory_bytes=256,
    network_bandwidths_per_level_Bps=(5e10 * 256, 5e10 * 256),
)


gpu_list = [
    V100_SXM2,
    A100,
    H100_SXM5,
    H100_SXM5_Superpod,
    H100_SXM5_Superpod_Singleton,
    H800_SXM5,
    TPUv5p,
    TPUv4,
    B100_SXM5_Global_NVLink_Low_Latency,
    B100_SXM5_Infinite_Network_Low_Latency,
]
gpu_dict = {gpu.name: gpu for gpu in gpu_list}
