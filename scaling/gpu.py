"""Core accelerator and communication cost model used by the scaling scripts."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

from functools import lru_cache
from itertools import product
from math import prod
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    from scaling.util import SECONDS_IN_YEAR, TENSOR_CORE_CHUNK_SIZE
else:
    from .util import SECONDS_IN_YEAR, TENSOR_CORE_CHUNK_SIZE

DEFAULT_GRID_CARBON_INTENSITY = 323.05
SECONDS_PER_KWH = 3.6e6
USEFUL_MEMORY_FRACTION = 0.75
THREADS_PER_SM = 128
SHARED_BANKS_PER_SM = 32
BYTES_PER_SHARED_BANK_PER_CYCLE = 4
SERVICE_LIFE_YEARS = 6

LOGIC_EMBODIED_CARBON_PER_100MM2 = {
    12: 1,
    7: 1.6,
    5: 1.9,
    4: 2.1,
}
HBM_EMBODIED_CARBON_PER_GB = {
    1: 1,
    2: 1.3,
    22: 1.35,
    3: 1.4,
}


class GPU:
    def __init__(
        self,
        name,
        bitwidth,
        flop_per_clock_per_thread,
        register_bytes_per_processing_block,
        num_sms,
        l2_Bps,
        l2_bytes,
        global_Bps,
        effective_utilization,
        max_clock_Hz,
        distributed_shared_memory,
        memory_bytes,
        latency_per_matmul_seconds,
        network_bandwidths_per_level_Bps,
        network_latency_per_level_seconds,
        level_sizes,
        technology,
        chip_area,
        static_power,
        dynamic_power,
        hbm_type,
        data_center=0,
        CPU=0,
        itself=0,
    ):
        """Create a hardware model.

        Network bandwidth values are assumed to be bidirectional.
        """
        spec = {
            "name": name,
            "bitwidth": bitwidth,
            "flop_per_clock_per_thread": dict(flop_per_clock_per_thread),
            "register_bytes_per_processing_block": register_bytes_per_processing_block,
            "num_sms": num_sms,
            "l2_Bps": l2_Bps,
            "l2_bytes": l2_bytes,
            "global_Bps": global_Bps,
            "effective_utilization": effective_utilization,
            "max_clock_Hz": max_clock_Hz,
            "distributed_shared_memory": distributed_shared_memory,
            "memory_bytes": memory_bytes,
            "latency_per_matmul_seconds": latency_per_matmul_seconds,
            "network_bandwidths_per_level_Bps": tuple(network_bandwidths_per_level_Bps),
            "network_latency_per_level_seconds": tuple(network_latency_per_level_seconds),
            "level_sizes": tuple(level_sizes),
            "technology": technology,
            "chip_area": chip_area,
            "static_power": static_power,
            "dynamic_power": dynamic_power,
            "hbm_type": hbm_type,
            "data_center": data_center,
            "CPU": CPU,
            "itself": itself,
        }
        if len(spec["network_bandwidths_per_level_Bps"]) != len(
            spec["network_latency_per_level_seconds"]
        ):
            raise ValueError(
                "network bandwidth and latency lists must have the same length"
            )

        self._spec = spec
        for field, value in spec.items():
            setattr(self, field, value)

        self.clock_Hz = self.max_clock_Hz * self.effective_utilization
        self.bytewidth = self.bitwidth / 8
        self.useful_register_bytes_per_processing_block = (
            USEFUL_MEMORY_FRACTION * self.register_bytes_per_processing_block
        )
        self.useful_l2_bytes = USEFUL_MEMORY_FRACTION * self.l2_bytes
        self.shared_Bps = (
            SHARED_BANKS_PER_SM
            * BYTES_PER_SHARED_BANK_PER_CYCLE
            * self.num_sms
            * self.clock_Hz
        )

        self.num_threads = THREADS_PER_SM * self.num_sms
        self.flop_per_s = (
            self.flop_per_clock_per_thread[self.bitwidth]
            * self.num_threads
            * self.clock_Hz
        )
        self.max_flop_per_s = (
            self.flop_per_clock_per_thread[self.bitwidth]
            * self.num_threads
            * self.max_clock_Hz
        )

        self.dsmem = self.distributed_shared_memory

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"GPU(name={self.name!r}, bitwidth={self.bitwidth}, num_sms={self.num_sms})"

    def to_spec(self) -> dict[str, Any]:
        """Return constructor arguments for recreating this GPU."""
        return dict(self._spec)

    def copy_with(self, **updates):
        """Return a fresh GPU with a few constructor arguments changed."""
        spec = self.to_spec()
        spec.update(updates)
        return GPU(**spec)

    def allreduce_time_sec(
        self,
        participants: int,
        words: int,
        network_level: int,
        cluster_size: int,
        repeat_sequential=1,
        repeat_parallel=1,
    ):
        """Compute reduce-scatter + all-gather duration at one network level."""
        bandwidth_time_sec = (
            2
            * (participants - 1)
            * words
            * repeat_sequential
            * repeat_parallel
            * self.bytewidth
            / (cluster_size * self.network_bandwidths_per_level_Bps[network_level] / 2)
        )
        latency_time_sec = (
            2
            * repeat_sequential
            * self.network_latency_per_level_seconds[network_level]
            if participants > 1
            else 0
        )
        return latency_time_sec, bandwidth_time_sec

    def p2p_time_sec(
        self,
        words: int,
        network_level: int,
        cluster_size: int,
        repeat_sequential=1,
        repeat_parallel=1,
    ):
        """Compute point-to-point communication duration at one network level."""
        bandwidth_time_sec = (
            words
            * repeat_sequential
            * repeat_parallel
            * self.bytewidth
            / (cluster_size * self.network_bandwidths_per_level_Bps[network_level] / 2)
        )
        latency_time_sec = (
            repeat_sequential * self.network_latency_per_level_seconds[network_level]
        )
        return latency_time_sec, bandwidth_time_sec

    def p2p_comm_cost(
        self,
        d_model,
        layers,
        batch_toks,
        N,
        N_PP_tup,
        N_EP_tup,
        pp_interleaving_factor,
    ):
        """Sum pipeline- and expert-parallel communication across the hierarchy."""
        N_PP = prod(N_PP_tup)
        N_EP = prod(N_EP_tup)
        num_levels = len(self.level_sizes) + 1
        pp_ep_comm_time_sec = 0
        pp_ep_latency_time_sec = 0

        for mode in ("bandwidth", "latency"):
            freq_sum = 0
            max_pp_level = max(
                [level for level, size in enumerate(N_PP_tup) if size > 1],
                default=-1,
            )
            max_ep_level = max(
                [level for level, size in enumerate(N_EP_tup) if size > 1],
                default=-1,
            )

            for pp_level, ep_level in product(
                range(-1, max_pp_level + 1),
                range(-1, max_ep_level + 1),
            ):
                if pp_level == -1:
                    num_transfers_fwd = layers - pp_interleaving_factor * N_PP
                elif pp_level == max_pp_level:
                    num_steps_fwd = pp_interleaving_factor * N_PP_tup[pp_level]
                    num_transfers_fwd = num_steps_fwd - 1
                else:
                    num_higherlevel_chunks_fwd = pp_interleaving_factor * prod(
                        N_PP_tup[(pp_level + 1) :]
                    )
                    num_transfers_fwd = num_higherlevel_chunks_fwd * (
                        N_PP_tup[pp_level] - 1
                    )
                pp_freq = num_transfers_fwd / (layers - 1)

                if mode == "bandwidth":
                    if ep_level == -1:
                        ep_freq = 1 / N_EP
                    else:
                        stationary_freq_nextlevel = 1 / prod(N_EP_tup[ep_level + 1 :])
                        stationary_freq_thislevel = 1 / prod(N_EP_tup[ep_level:])
                        ep_freq = (
                            stationary_freq_nextlevel - stationary_freq_thislevel
                        )
                else:
                    ep_freq = ep_level == max_ep_level

                freq = pp_freq * ep_freq
                freq_sum += freq
                level = max(pp_level, ep_level)
                if level < 0:
                    continue

                repeat_sequential = 2 * (layers - 1) * freq
                repeat_parallel = batch_toks
                this_latency_sec, this_comm_sec = self.p2p_time_sec(
                    d_model,
                    level,
                    N,
                    repeat_sequential=repeat_sequential,
                    repeat_parallel=repeat_parallel,
                )
                if mode == "bandwidth":
                    pp_ep_comm_time_sec += this_comm_sec
                else:
                    pp_ep_latency_time_sec += this_latency_sec

            assert abs(1 - freq_sum) < 1e-9

        return pp_ep_latency_time_sec, pp_ep_comm_time_sec

    @lru_cache(maxsize=None)
    def matmul_time_seconds(self, d1, d2, b, for_weight_grads=False):
        """Estimate matmul time including memory traffic and kernel latency.

        This is used for three matrix multiplications:
        - Y = W X
        - dL/dX = W^T (dL/dY)
        - dL/dW = (dL/dY) X^T
        """
        global_tofrom_l2_io_bytes, _ = self._matmul_io_bytes_between_levels(
            d1,
            d2,
            b,
            max(
                self.useful_l2_bytes,
                4 * self.useful_register_bytes_per_processing_block,
            ),
            for_weight_grads=for_weight_grads,
        )

        l2_tofrom_sm_io_bytes, dsmem_io_bytes = self._matmul_io_bytes_between_levels(
            d1,
            d2,
            b,
            4 * self.useful_register_bytes_per_processing_block,
            num_concurrent=self.num_sms,
            distributed_memory=self.dsmem,
            for_weight_grads=for_weight_grads,
        )

        sm_tofrom_registers_io_bytes, _ = self._matmul_io_bytes_between_levels(
            d1,
            d2,
            b,
            self.useful_register_bytes_per_processing_block,
            num_concurrent=4 * self.num_sms,
            for_weight_grads=for_weight_grads,
        )

        global_io_bytes = global_tofrom_l2_io_bytes
        l2_io_bytes = global_tofrom_l2_io_bytes + l2_tofrom_sm_io_bytes
        sm_io_bytes = (
            l2_tofrom_sm_io_bytes + dsmem_io_bytes + sm_tofrom_registers_io_bytes
        )

        d1_chunks = np.ceil(d1 / TENSOR_CORE_CHUNK_SIZE)
        d2_chunks = np.ceil(d2 / TENSOR_CORE_CHUNK_SIZE)
        b_chunks = np.ceil(b / TENSOR_CORE_CHUNK_SIZE)
        flop = 2 * d1_chunks * d2_chunks * b_chunks * TENSOR_CORE_CHUNK_SIZE**3

        time_s = np.maximum(
            np.maximum(global_io_bytes / self.global_Bps, l2_io_bytes / self.l2_Bps),
            np.maximum(sm_io_bytes / self.shared_Bps, flop / self.flop_per_s),
        )
        time_s += self.latency_per_matmul_seconds
        return time_s

    def _tile(self, m, n, max_tile_bytes):
        """Return the approximate number of tile rows and columns."""
        total_words = m * n
        total_bytes = total_words * self.bytewidth
        tile_count = np.ceil(total_bytes / max_tile_bytes)
        words_per_tile = total_words / tile_count
        tile_m = np.maximum(np.minimum(m, np.sqrt(words_per_tile)), words_per_tile / n)
        tile_n = words_per_tile / tile_m
        return m / tile_m, n / tile_n

    def _matmul_io_bytes_between_levels(
        self,
        d1,
        d2,
        b,
        max_tile_bytes,
        num_concurrent=1,
        distributed_memory=False,
        for_weight_grads=False,
    ):
        """Compute IO volume between adjacent memory hierarchy levels."""
        weight_words = d1 * d2
        weight_bytes = weight_words * self.bytewidth
        lefthand_activation_bytes = d1 * b * self.bytewidth
        righthand_activation_bytes = d2 * b * self.bytewidth

        weight_grad_bytes = weight_bytes
        weights_and_grads_fit_in_lower_level = (
            weight_bytes + weight_grad_bytes <= max_tile_bytes * num_concurrent
        )

        if distributed_memory:
            num_big_rows, num_big_cols = self._tile(
                d1,
                d2,
                max_tile_bytes * num_concurrent,
            )
            num_small_rows, num_small_cols = self._tile(d1, d2, max_tile_bytes)
        else:
            num_big_rows, num_big_cols = self._tile(d1, d2, max_tile_bytes)
            num_small_rows, num_small_cols = 1, 1

        interlevel_io_bytes = 0
        dist_io_bytes = 0
        if not weights_and_grads_fit_in_lower_level:
            if for_weight_grads:
                interlevel_io_bytes += 2 * weight_grad_bytes
            else:
                interlevel_io_bytes += weight_bytes

        interlevel_io_bytes += num_big_rows * righthand_activation_bytes
        if num_small_rows > 1:
            dist_io_bytes += num_small_rows * righthand_activation_bytes

        if for_weight_grads:
            interlevel_io_bytes += num_big_cols * lefthand_activation_bytes
            if num_small_cols > 1:
                dist_io_bytes += num_small_cols * lefthand_activation_bytes
        else:
            dist_io_bytes += 2 * (num_small_cols - 1) * lefthand_activation_bytes
            interlevel_io_bytes += (2 * num_big_cols - 1) * lefthand_activation_bytes

        return interlevel_io_bytes, dist_io_bytes

    def get_operational_carbon(
        self,
        utilization,
        years=0.25,
        carbon_intensity=DEFAULT_GRID_CARBON_INTENSITY,
    ):
        power_watts = self.static_power + utilization * self.dynamic_power
        energy_kwh = power_watts * years * SECONDS_IN_YEAR / SECONDS_PER_KWH
        return energy_kwh * carbon_intensity / 1000

    def get_operational_carbon_CI(self, utilization, years=0.25, CI=323.05):
        return self.get_operational_carbon(
            utilization,
            years=years,
            carbon_intensity=CI,
        )

    def get_embodied_carbon(self, years=0.25):
        logic_carbon = LOGIC_EMBODIED_CARBON_PER_100MM2.get(self.technology, 0)
        memory_carbon = HBM_EMBODIED_CARBON_PER_GB.get(self.hbm_type, 0)

        logic_emb = self.chip_area / 100 * logic_carbon
        mem_emb = self.memory_bytes / 1e9 * memory_carbon
        total = logic_emb + mem_emb

        if self.itself == 0:
            total = total * 5 + 200 + 112
        else:
            total = self.itself + self.CPU + self.data_center

        return total * years / SERVICE_LIFE_YEARS
