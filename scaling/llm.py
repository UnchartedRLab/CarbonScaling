"""LLM scaling model and parallelism search used by the plotting scripts."""

# ---------------------------------------------------------------------------
# Allow running the module directly as a script by adding the project root
# to sys.path so that sibling packages (scaling.gpu, scaling.util) resolve.
# ---------------------------------------------------------------------------
from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Standard-library imports
# ---------------------------------------------------------------------------
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import gcd, isqrt, prod

import numpy as np

# ---------------------------------------------------------------------------
# Internal package imports – handles both direct execution and package use.
# ---------------------------------------------------------------------------
if __package__ in {None, ""}:
    from scaling.gpu import GPU
    from scaling.util import (
        ROUNDING_LIST,
        SECONDS_IN_YEAR,
        closest,
        divisors,
        factorizations,
    )
else:
    from .gpu import GPU
    from .util import (
        ROUNDING_LIST,
        SECONDS_IN_YEAR,
        closest,
        divisors,
        factorizations,
    )

# ---------------------------------------------------------------------------
# Scaling-law constants used throughout the model.
# ---------------------------------------------------------------------------
MODEL_TO_FF_RATIO = 4  # d_ff = 4 * d_model (standard Transformer FF ratio)
REFERENCE_D_MODEL = 12288  # reference model width for sparsity / loss scaling
REFERENCE_BATCH_SIZE = 2048  # reference batch size (in sequences)
REFERENCE_COMPUTE = 3e23  # reference training FLOP for critical-batch-size scaling
OPTIMAL_DATASET_TOKENS_PER_PARAM = 20  # Chinchilla optimal tokens-per-parameter ratio
FORWARD_BACKWARD_FLOP_FACTOR = 6  # 6 * N_param FLOP per token (3 fwd + 3 bwd)


# ---------------------------------------------------------------------------
# Network-hierarchy parallelism partitioning
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def parallelism_partitions(
    N_DP: int,
    N_TP_model: int,
    N_TP_ff: int,
    N_PP: int,
    N_EP: int,
    level_sizes,
):
    """Enumerate ways to map total parallelism onto the network hierarchy.

    Each returned item is a tuple of five tuples describing the hierarchy-level
    decomposition for DP, model-TP, FF-TP, PP, and EP respectively. One implicit
    top level is always added so the product of the per-level factors matches the
    total parallelism degree.
    """
    level_sizes = tuple(level_sizes)
    parallelism = (N_DP, N_TP_model, N_TP_ff, N_PP, N_EP)
    num_gpus = prod(parallelism)

    # Truncate the level hierarchy once the cumulative product covers all GPUs.
    adjusted_level_sizes = []
    running_product = 1
    for level_size in level_sizes:
        running_product *= level_size
        if running_product < num_gpus:
            adjusted_level_sizes.append(level_size)
            continue
        adjusted_level_sizes.append(num_gpus // (running_product // level_size))
        break
    adjusted_level_sizes += [1] * (len(level_sizes) - len(adjusted_level_sizes))

    # For each level, factor the parallelism dimensions across the hierarchy.
    result = []
    for factorization in product(
        *[factorizations(level_size, count=5) for level_size in adjusted_level_sizes]
    ):
        # Skip if this factorisation doesn't evenly divide the parallelism counts.
        if not all(
            parallelism[index] % prod(level[index] for level in factorization) == 0
            for index in range(5)
        ):
            continue

        # Build the partition tuple: one entry per level, plus a top-level residue.
        partition = tuple(
            tuple(level[index] for level in factorization)
            + (parallelism[index] // prod(level[index] for level in factorization),)
            for index in range(5)
        )
        result.append(partition)

    return result


# ---------------------------------------------------------------------------
# Scaling-law utility functions
# ---------------------------------------------------------------------------


def llm_loss(N_para, G_value):
    """Predict validation loss from parameter count and width ratio G = d_model / d_ref."""
    return (
        (18.1 + 2.1 / (G_value) ** 0.58) * N_para ** (-0.115)
        + 30.8 / (20 * N_para) ** 0.147
        + 0.47
    )


def critical_batch_size(training_compute, seq_len, sparsity_factor=1):
    """Compute the critical (minimum-loss) batch size for a given training budget."""
    bs = (
        sparsity_factor ** (1 / 2)
        * (training_compute / REFERENCE_COMPUTE) ** (1 / 6)
        * REFERENCE_BATCH_SIZE
        * REFERENCE_BATCH_SIZE
        / seq_len
    )
    return sparsity_factor * closest(ROUNDING_LIST, bs / sparsity_factor)


def critical_batch_size_deepseek(training_compute, seq_len, sparsity_factor=1):
    """Alternative critical-batch-size formula fitted to DeepSeek-style scaling runs."""
    bs = (1 / seq_len) * sparsity_factor ** (1 / 2) * 0.2920 * training_compute**0.3271
    return sparsity_factor * closest(ROUNDING_LIST, bs / sparsity_factor)


def number_of_layers(d_model, d_ff):
    """Heuristic for the number of Transformer layers from model dimensions."""
    return closest(ROUNDING_LIST, 0.10056 * (d_model * d_ff) ** 0.3751)


def calc_sparsity_factor(d_model, d_ff):
    """MoE sparsity factor (number of experts routed per token) derived from width."""
    sf = 8 * (d_model * d_ff / (MODEL_TO_FF_RATIO * REFERENCE_D_MODEL**2)) ** 0.5
    return closest(ROUNDING_LIST, sf)


def compute_optimal_dataset_size(number_of_params: int) -> int:
    """Chinchilla-optimal number of training tokens for a given parameter count."""
    return OPTIMAL_DATASET_TOKENS_PER_PARAM * number_of_params


# ---------------------------------------------------------------------------
# Data class that stores the best parallelism configuration found during search
# ---------------------------------------------------------------------------


@dataclass
class RECORD:
    """Holds optimal parallelism configuration and timing breakdowns."""

    best_time_sec: float = np.inf

    # Scalar parallelism degrees for the winning configuration.
    N_TP_model_opt: float = 0.0
    N_TP_ff_opt: float = 0.0
    N_DP_opt: float = 0.0
    N_PP_opt: float = 0.0
    N_EP_opt: float = 0.0

    # Per-hierarchy-level partition tuples for the winning configuration.
    N_TP_model_tup_opt: tuple = ()
    N_TP_ff_tup_opt: tuple = ()
    N_DP_tup_opt: tuple = ()
    N_PP_tup_opt: tuple = ()
    N_EP_tup_opt: tuple = ()

    # Micro-batch and pipeline configuration of the winning configuration.
    num_of_microbatches_opt: float = 0.0
    utilization_opt: float = 0.0
    pp_interleaving_factor_opt: float = 0.0
    recompute_activations_opt: bool = False

    # Timing breakdown of the winning configuration (total over full training).
    tp_time_sec_opt: float = 0.0
    pp_time_sec_opt: float = 0.0
    dp_time_sec_opt: float = 0.0
    latency_time_sec_opt: float = 0.0


class LLM:
    """Scaling model for either sparse/MoE-style or explicitly dense LLMs.

    Derives all architecture parameters from d_model, computes the critical
    batch size, and provides a parallelism search that finds the fastest
    configuration of DP/TP/PP/EP for a given cluster size.
    """

    def __init__(
        self,
        d_model=0,
        overlap_TP=0,
        overlap_PP=0,
        overlap_DP=0,
        seq_len=1024,
        interleaving=True,
        zero_bubble=True,
        recompute_activation=True,
        zero_stage=0,
        dense=False,
    ):
        # ------------------------------------------------------------------
        # Model dimensions & system configuration
        # ------------------------------------------------------------------
        self.d_model = d_model
        self.d_ff = MODEL_TO_FF_RATIO * self.d_model

        self.overlap_TP = overlap_TP
        self.overlap_PP = overlap_PP
        self.overlap_DP = overlap_DP
        self.seq_len = seq_len
        self.interleaving = interleaving
        self.consider_zero_bubble_pp = zero_bubble
        self.zero_stage = zero_stage
        self.dense = dense

        # ------------------------------------------------------------------
        # Derived architecture properties (layers, sparsity, parameters)
        # ------------------------------------------------------------------
        self.layer_num = number_of_layers(self.d_model, self.d_ff)
        if self.dense:
            self.sparsity_factor = 1
        else:
            self.sparsity_factor = calc_sparsity_factor(self.d_model, self.d_ff)
        self.N_param = (
            2 * self.d_model * self.d_ff * self.layer_num * self.sparsity_factor
        )

        # ------------------------------------------------------------------
        # Chinchilla-optimal compute budget, loss, and batch size
        # ------------------------------------------------------------------
        self.D = compute_optimal_dataset_size(self.N_param)
        self.chinchilla_optimal_compute_flop = (
            FORWARD_BACKWARD_FLOP_FACTOR * self.N_param * self.D / self.sparsity_factor
        )
        self.loss = llm_loss(self.N_param, self.d_model / REFERENCE_D_MODEL)
        self.batch_size = critical_batch_size(
            self.chinchilla_optimal_compute_flop,
            self.seq_len,
            self.sparsity_factor,
        )
        self.batch_size_tokens = self.batch_size * self.seq_len
        self.recompute_activations = recompute_activation

        # ------------------------------------------------------------------
        # Records for best (and sub-best) parallelism configurations found.
        # ------------------------------------------------------------------
        self.record = RECORD()
        self.second_record = RECORD(best_time_sec=-1)

    # ------------------------------------------------------------------
    # Memory model: estimates total GPU memory required per DP replica
    # for parameters, optimizer states, gradients, and activations.
    # ------------------------------------------------------------------

    def training_memory_reqs_bytes(
        self,
        precision_bytes,
        optimizer_overhead_factor,
        N_PP,
        N_DP,
        microbatch_size_tokens,
    ):
        # Parameter memory (potentially sharded by ZeRO-3).
        parameters_memory_bytes = self.N_param * precision_bytes * N_DP
        # Optimizer states (e.g., Adam has 2x momentum + variance).
        optimizer_memory_bytes = (
            self.N_param * precision_bytes * optimizer_overhead_factor
        )
        # Gradient memory.
        gradients_memory_bytes = self.N_param * precision_bytes

        # ZeRO stage reductions: shard optimizer (stage 1), gradients (stage 2),
        # and parameters (stage 3) across DP ranks.
        if self.zero_stage >= 1:
            optimizer_memory_bytes //= N_DP
        if self.zero_stage >= 2:
            gradients_memory_bytes //= N_DP
        if self.zero_stage >= 3:
            parameters_memory_bytes //= N_DP

        # Number of microbatches kept in-flight in the pipeline.
        if self.consider_zero_bubble_pp:
            microbatches_kept_in_memory = 2 * N_PP - 1
        else:
            microbatches_kept_in_memory = N_PP

        # Activation memory: without recompute we store all layers; with
        # recompute we only store a single layer's worth of activations.
        if self.recompute_activations:
            activations_memory_bytes = (
                self.d_model
                * N_PP
                * precision_bytes
                * microbatch_size_tokens
                * microbatches_kept_in_memory
                * N_DP
                * self.sparsity_factor
            )
        else:
            activations_memory_bytes = (
                (self.d_model + self.d_ff)
                * precision_bytes
                * microbatch_size_tokens
                * microbatches_kept_in_memory
                * self.layer_num
                * N_DP
                * self.sparsity_factor
            )

        return (
            parameters_memory_bytes
            + optimizer_memory_bytes
            + gradients_memory_bytes
            + activations_memory_bytes
        )

    # ------------------------------------------------------------------
    # Timing model: computes total training wall-clock time and
    # breakdown for a given parallelism configuration.
    # ------------------------------------------------------------------

    def training_results(
        self,
        gpu,
        num_of_microbatches,
        N_DP_tup,
        N_TP_model_tup,
        N_TP_ff_tup,
        N_PP_tup,
        N_EP_tup,
        pp_interleaving_factor=1,
    ):
        # Flatten hierarchy tuples to scalar parallelism degrees.
        N_EP = prod(N_EP_tup)
        N_DP = prod(N_DP_tup)
        N_TP_model = prod(N_TP_model_tup)
        N_TP_ff = prod(N_TP_ff_tup)
        N_PP = prod(N_PP_tup)

        # ------------------------------------------------------------------
        # Idealised arithmetic time (no communication overhead).
        # ------------------------------------------------------------------
        N = N_DP * N_TP_model * N_TP_ff * N_PP * N_EP
        cost_fwd_pass_fma = self.N_param / self.sparsity_factor
        arithmetic_time_sec = (
            FORWARD_BACKWARD_FLOP_FACTOR
            * cost_fwd_pass_fma
            * self.batch_size
            * self.seq_len
            / (gpu.max_flop_per_s * N)
        )

        # ------------------------------------------------------------------
        # Realistic matmul time per layer per microbatch, accounting for
        # the actual matrix shapes after TP sharding.
        # ------------------------------------------------------------------
        d_ff_shard = self.d_ff // N_TP_ff
        d_model_shard = self.d_model // N_TP_model
        batch_shard = self.batch_size_tokens // (
            N_DP * num_of_microbatches * self.sparsity_factor
        )

        # The six matmuls in a standard Transformer layer:
        #   Q/K/V/ O proj (fwd), Q/K/V/O proj (bwd, where the grads are
        #   computed for the other side of each matmul).
        matmul_shapes = (
            (d_ff_shard, d_model_shard, False),
            (d_model_shard, d_ff_shard, False),
            (d_ff_shard, d_model_shard, True),
            (d_model_shard, d_ff_shard, False),
            (d_ff_shard, d_model_shard, False),
            (d_model_shard, d_ff_shard, True),
        )
        real_matmul_time_sec_per_layer_per_microbatch = sum(
            gpu.matmul_time_seconds(
                lhs,
                rhs,
                batch_shard,
                for_weight_grads=for_weight_grads,
            )
            for lhs, rhs, for_weight_grads in matmul_shapes
        )

        # Scale by number of layers per PP stage, experts per EP rank,
        # and total microbatches.
        real_matmul_time_sec = (
            (self.layer_num // N_PP)
            * (self.sparsity_factor // N_EP)
            * num_of_microbatches
            * real_matmul_time_sec_per_layer_per_microbatch
        )

        # ------------------------------------------------------------------
        # Communication time: DP all-reduce (gradients, ZeRO), TP all-reduce
        # (activations across model/FF shards), and PP/EP p2p transfers.
        # ------------------------------------------------------------------
        dp_comm_time_sec = 0
        dp_latency_time_sec = 0
        tp_comm_time_sec = 0
        tp_latency_time_sec = 0

        # Walk through each level of the network hierarchy.
        for level in range(len(N_DP_tup)):
            # --- Data-parallel gradient all-reduce ---
            local_dp_latency_sec, local_dp_comm_sec = gpu.allreduce_time_sec(
                N_DP_tup[level],
                self.N_param,
                level,
                N,
                repeat_sequential=1,
                repeat_parallel=prod(N_DP_tup[(level + 1) :]),
            )
            dp_latency_time_sec += local_dp_latency_sec
            dp_comm_time_sec = max(local_dp_comm_sec, dp_comm_time_sec)

            # --- ZeRO-2: gradient shard reduction ---
            if self.zero_stage >= 2:
                local_zero_grad_latency_sec, local_zero_grad_comm_sec = (
                    gpu.allreduce_time_sec(
                        N_DP_tup[level],
                        self.N_param,
                        level,
                        N,
                        repeat_sequential=2,
                        repeat_parallel=prod(N_DP_tup[(level + 1) :]),
                    )
                )
                dp_comm_time_sec += local_zero_grad_comm_sec
                dp_latency_time_sec += local_zero_grad_latency_sec

            # --- ZeRO-3: parameter shard broadcast ---
            if self.zero_stage >= 3:
                local_zero_param_latency_sec, local_zero_param_comm_sec = (
                    gpu.allreduce_time_sec(
                        N_DP_tup[level],
                        self.N_param,
                        level,
                        N,
                        repeat_sequential=2,
                        repeat_parallel=prod(N_DP_tup[(level + 1) :]),
                    )
                )
                dp_comm_time_sec += local_zero_param_comm_sec
                dp_latency_time_sec += local_zero_param_latency_sec

            # --- Tensor-parallel all-reduce for FF shards ---
            local_tp_ff_latency_sec, local_tp_ff_comm_sec = gpu.allreduce_time_sec(
                N_TP_model_tup[level],
                self.d_ff,
                level,
                N,
                repeat_sequential=2 * self.layer_num,
                repeat_parallel=self.batch_size_tokens
                * prod(N_TP_model_tup[(level + 1) :]),
            )
            # --- Tensor-parallel all-reduce for model-dimension shards ---
            local_tp_model_latency_sec, local_tp_model_comm_sec = (
                gpu.allreduce_time_sec(
                    N_TP_ff_tup[level],
                    self.d_model,
                    level,
                    N,
                    repeat_sequential=2 * self.layer_num,
                    repeat_parallel=self.batch_size_tokens
                    * prod(N_TP_ff_tup[(level + 1) :]),
                )
            )

            # TP bandwidth is bottlenecked by the slowest level (max, not sum).
            tp_comm_time_sec = max(
                local_tp_ff_comm_sec + local_tp_model_comm_sec,
                tp_comm_time_sec,
            )
            tp_latency_time_sec += local_tp_ff_latency_sec + local_tp_model_latency_sec

        # --- Pipeline-parallel & expert-parallel point-to-point communication ---
        pp_ep_latency_time_sec, pp_ep_comm_time_sec = gpu.p2p_comm_cost(
            self.d_model,
            self.layer_num,
            self.batch_size_tokens,
            N,
            N_PP_tup,
            N_EP_tup,
            pp_interleaving_factor,
        )

        # ------------------------------------------------------------------
        # Activation recomputation overhead: extra 1/3 compute, 1/2 comm.
        # ------------------------------------------------------------------
        if self.recompute_activations:
            real_matmul_time_sec *= 1 + 1 / 3
            tp_comm_time_sec *= 1 + 1 / 2
            tp_latency_time_sec *= 1 + 1 / 2
            pp_ep_comm_time_sec *= 1 + 1 / 2
            pp_ep_latency_time_sec *= 1 + 1 / 2

        # ------------------------------------------------------------------
        # Combine overlapped and non-overlapped communication with compute.
        # ------------------------------------------------------------------
        nonoverlapped_pipeline_network_time_sec = (
            1 - self.overlap_PP
        ) * pp_ep_comm_time_sec + (1 - self.overlap_TP) * tp_comm_time_sec
        overlapped_pipeline_network_time_sec = (
            self.overlap_PP * pp_ep_comm_time_sec + self.overlap_TP * tp_comm_time_sec
        )
        pipeline_latency_time_sec = tp_latency_time_sec + pp_ep_latency_time_sec

        # Pipeline bubble: idle time from pipeline flushing.
        if self.consider_zero_bubble_pp:
            pipeline_bubble_fraction = 0
        else:
            z = (pp_interleaving_factor - 1) * max(0, N_PP - num_of_microbatches)
            pipeline_bubble_fraction = (z + N_PP - 1) / (
                z + N_PP - 1 + pp_interleaving_factor * num_of_microbatches
            )

        # Overlapped portion: compute and network happen simultaneously.
        overlapped_pipeline_time_sec = max(
            real_matmul_time_sec,
            overlapped_pipeline_network_time_sec,
        )
        if self.consider_zero_bubble_pp:
            overlapped_pipeline_network_time_sec = max(
                overlapped_pipeline_network_time_sec,
                pipeline_latency_time_sec,
            )

        pipeline_time_sec = (
            overlapped_pipeline_time_sec + nonoverlapped_pipeline_network_time_sec
        ) / (1 - pipeline_bubble_fraction)
        if not self.consider_zero_bubble_pp:
            pipeline_time_sec += pipeline_latency_time_sec

        # DP communication: overlapped (max) or serial (add).
        if self.overlap_DP:
            total_time_sec = max(pipeline_time_sec, dp_comm_time_sec)
        else:
            total_time_sec = pipeline_time_sec + dp_comm_time_sec
        total_time_sec += dp_latency_time_sec

        # ------------------------------------------------------------------
        # Return total training time and per-component breakdowns.
        # ------------------------------------------------------------------
        num_batches = self.D / self.batch_size_tokens
        return (
            num_batches * total_time_sec,
            arithmetic_time_sec / total_time_sec,
            tp_comm_time_sec * num_batches,
            dp_comm_time_sec * num_batches,
            pp_ep_comm_time_sec * num_batches,
            num_batches * (pipeline_latency_time_sec + dp_latency_time_sec),
        )

    # ------------------------------------------------------------------
    # Helper methods for the parallelism search
    # ------------------------------------------------------------------

    def _optimistic_gpu(self, gpu: GPU) -> GPU:
        """Collapse the network hierarchy into a single flat topology.
        Used as an upper-bound filter to quickly reject slow configurations.
        """
        return gpu.copy_with(
            network_bandwidths_per_level_Bps=(
                sum(gpu.network_bandwidths_per_level_Bps),
            ),
            network_latency_per_level_seconds=(
                min(gpu.network_latency_per_level_seconds),
            ),
            level_sizes=(),
        )

    def _tensor_parallel_ff_candidates(self, N_TP):
        """Return plausible splits of N_TP into N_TP_ff (the FF dimension).
        Constrained so that the FF-TP degree is within [sqrt, 4*sqrt] of total TP.
        """
        return [
            divisor
            for divisor in divisors(N_TP)
            if isqrt(N_TP) <= divisor <= 4 * isqrt(N_TP)
        ]

    def _zero_bubble_possibilities(self):
        """Whether to consider the zero-bubble pipeline scheduler."""
        if self.consider_zero_bubble_pp:
            return [False, True]
        return [False]

    def _microbatch_candidates(self, N_DP, N_PP, zero_bubble_pp):
        """Enumerate valid micro-batch counts that divide the per-DP token budget."""
        microbatch_candidates = sorted(
            divisor
            for divisor in divisors(
                self.batch_size_tokens // (self.sparsity_factor * N_DP)
            )
            if divisor >= (2 * N_PP if zero_bubble_pp else N_PP)
        )
        assert self.interleaving is True
        if zero_bubble_pp:
            return microbatch_candidates[:1]
        return microbatch_candidates[:4]

    def _interleaving_candidates(self, N_PP, zero_bubble_pp):
        """Possible pipeline-interleaving factors for the given PP degree."""
        if not self.interleaving:
            return [1]
        if (not zero_bubble_pp) and N_PP > 1:
            return [self.layer_num // N_PP]
        return [1]

    def _fits_memory(self, gpu, N, N_PP, N_DP, microbatch_size_tokens):
        """Check whether the model + optimizer + activations fit in GPU memory."""
        return N * gpu.memory_bytes >= self.training_memory_reqs_bytes(
            gpu.bytewidth,
            4,
            N_PP,
            N_DP,
            microbatch_size_tokens,
        )

    def _is_better_record(
        self, record, time_sec, tp_time_sec, dp_time_sec, pp_time_sec
    ):
        """Compare a candidate result against the current best.
        Tie-breaking: lower total communication time wins.
        """
        if time_sec < record.best_time_sec:
            return True
        if time_sec != record.best_time_sec:
            return False
        return (
            tp_time_sec + dp_time_sec + pp_time_sec
            < record.tp_time_sec_opt + record.pp_time_sec_opt + record.dp_time_sec_opt
        )

    def _assign_record(
        self,
        record,
        *,
        N_TP_model,
        N_TP_ff,
        N_DP,
        N_PP,
        N_EP,
        N_TP_model_tup,
        N_TP_ff_tup,
        N_DP_tup,
        N_PP_tup,
        N_EP_tup,
        num_of_microbatches,
        pp_interleaving_factor,
        recompute_activations,
        time_sec,
        utilization,
        tp_time_sec,
        dp_time_sec,
        pp_time_sec,
        latency_time_sec,
    ):
        """Write a candidate parallelism configuration into a RECORD struct."""
        record.N_TP_model_tup_opt = N_TP_model_tup
        record.N_TP_ff_tup_opt = N_TP_ff_tup
        record.N_DP_tup_opt = N_DP_tup
        record.N_PP_tup_opt = N_PP_tup
        record.N_EP_tup_opt = N_EP_tup

        record.N_TP_model_opt = N_TP_model
        record.N_TP_ff_opt = N_TP_ff
        record.N_DP_opt = N_DP
        record.N_PP_opt = N_PP
        record.N_EP_opt = N_EP

        record.tp_time_sec_opt = tp_time_sec
        record.pp_time_sec_opt = pp_time_sec
        record.dp_time_sec_opt = dp_time_sec
        record.latency_time_sec_opt = latency_time_sec

        record.num_of_microbatches_opt = num_of_microbatches
        record.pp_interleaving_factor_opt = pp_interleaving_factor
        record.recompute_activations_opt = recompute_activations

        record.best_time_sec = time_sec
        record.utilization_opt = utilization

    # ------------------------------------------------------------------
    # Core parallelism search: enumerates 5D parallelism configurations
    # and picks the fastest one under the target cluster size N.
    # ------------------------------------------------------------------

    def _search_parallelism(self, gpu: GPU, N, alpha=None):
        gpu_optimistic = self._optimistic_gpu(gpu)
        # EP degree is bounded by the sparsity factor (number of experts).
        N_EP = gcd(N, self.sparsity_factor)

        # Enumerate all valid factorisations of remaining GPUs into TP, DP, PP.
        # div_constraints ensures dimensions divide evenly.
        for N_TP, N_DP, N_PP in factorizations(
            N // N_EP,
            count=3,
            div_constraints=(
                self.d_model * self.d_ff,
                self.batch_size_tokens,
                self.layer_num,
            ),
        ):
            # Split the TP degree into a feed-forward shard and a model shard.
            for N_TP_ff in self._tensor_parallel_ff_candidates(N_TP):
                N_TP_model = N_TP // N_TP_ff
                if self.d_model % N_TP_model != 0 or self.d_ff % N_TP_ff != 0:
                    continue

                # Try both with and without zero-bubble pipeline if enabled.
                for zero_bubble_pp in self._zero_bubble_possibilities():
                    # Enumerate micro-batch counts that fit the memory budget.
                    for num_of_microbatches in self._microbatch_candidates(
                        N_DP,
                        N_PP,
                        zero_bubble_pp,
                    ):
                        microbatch_size_tokens = self.batch_size_tokens // (
                            self.sparsity_factor * N_DP * num_of_microbatches
                        )
                        recompute_activations = False
                        if not self._fits_memory(
                            gpu,
                            N,
                            N_PP,
                            N_DP,
                            microbatch_size_tokens,
                        ):
                            continue

                        # Choose the pipeline interleaving factor.
                        for pp_interleaving_factor in self._interleaving_candidates(
                            N_PP,
                            zero_bubble_pp,
                        ):
                            # Quick filter: evaluate with a flat (optimistic)
                            # network model. If even that is not good enough, skip.
                            optimistic_time_sec, _, _, _, _, _ = self.training_results(
                                gpu_optimistic,
                                num_of_microbatches,
                                (N_DP,),
                                (N_TP_model,),
                                (N_TP_ff,),
                                (N_PP,),
                                (N_EP,),
                                pp_interleaving_factor,
                            )
                            if optimistic_time_sec > self.record.best_time_sec:
                                continue

                            # Enumerate all hierarchy-level partitions for this
                            # combination of parallelism degrees.
                            for (
                                N_DP_tup,
                                N_TP_model_tup,
                                N_TP_ff_tup,
                                N_PP_tup,
                                N_EP_tup,
                            ) in parallelism_partitions(
                                N_DP,
                                N_TP_model,
                                N_TP_ff,
                                N_PP,
                                N_EP,
                                gpu.level_sizes,
                            ):
                                # Evaluate the full model with real GPU topology.
                                (
                                    time_sec,
                                    utilization,
                                    tp_time_sec,
                                    dp_time_sec,
                                    pp_time_sec,
                                    latency_time_sec,
                                ) = self.training_results(
                                    gpu,
                                    num_of_microbatches,
                                    N_DP_tup,
                                    N_TP_model_tup,
                                    N_TP_ff_tup,
                                    N_PP_tup,
                                    N_EP_tup,
                                    pp_interleaving_factor,
                                )

                                # If alpha is set, record sub-optimal candidates
                                # whose time is within alpha × best_time_sec.
                                if (
                                    alpha is not None
                                    and time_sec > self.record.best_time_sec * alpha
                                ):
                                    self._assign_record(
                                        self.second_record,
                                        N_TP_model=N_TP_model,
                                        N_TP_ff=N_TP_ff,
                                        N_DP=N_DP,
                                        N_PP=N_PP,
                                        N_EP=N_EP,
                                        N_TP_model_tup=N_TP_model_tup,
                                        N_TP_ff_tup=N_TP_ff_tup,
                                        N_DP_tup=N_DP_tup,
                                        N_PP_tup=N_PP_tup,
                                        N_EP_tup=N_EP_tup,
                                        num_of_microbatches=num_of_microbatches,
                                        pp_interleaving_factor=pp_interleaving_factor,
                                        recompute_activations=recompute_activations,
                                        time_sec=time_sec,
                                        utilization=utilization,
                                        tp_time_sec=tp_time_sec,
                                        dp_time_sec=dp_time_sec,
                                        pp_time_sec=pp_time_sec,
                                        latency_time_sec=latency_time_sec,
                                    )

                                # Update the global best record if this
                                # configuration is faster (or tied but less comm).
                                if self._is_better_record(
                                    self.record,
                                    time_sec,
                                    tp_time_sec,
                                    dp_time_sec,
                                    pp_time_sec,
                                ):
                                    self._assign_record(
                                        self.record,
                                        N_TP_model=N_TP_model,
                                        N_TP_ff=N_TP_ff,
                                        N_DP=N_DP,
                                        N_PP=N_PP,
                                        N_EP=N_EP,
                                        N_TP_model_tup=N_TP_model_tup,
                                        N_TP_ff_tup=N_TP_ff_tup,
                                        N_DP_tup=N_DP_tup,
                                        N_PP_tup=N_PP_tup,
                                        N_EP_tup=N_EP_tup,
                                        num_of_microbatches=num_of_microbatches,
                                        pp_interleaving_factor=pp_interleaving_factor,
                                        recompute_activations=recompute_activations,
                                        time_sec=time_sec,
                                        utilization=utilization,
                                        tp_time_sec=tp_time_sec,
                                        dp_time_sec=dp_time_sec,
                                        pp_time_sec=pp_time_sec,
                                        latency_time_sec=latency_time_sec,
                                    )

    # ------------------------------------------------------------------
    # Cached public entry points for the parallelism search.
    # ------------------------------------------------------------------

    @lru_cache(maxsize=None)
    def optimal_parallelism(self, gpu: GPU, N):
        """Find the best parallelism config for a given cluster of N GPUs."""
        self._search_parallelism(gpu, N)

    @lru_cache(maxsize=None)
    def optimal_parallelism_sub(self, gpu: GPU, N, alpha):
        """Like optimal_parallelism, but also populates second_record with
        candidates within alpha × best_time."""
        self._search_parallelism(gpu, N, alpha=alpha)

    # ------------------------------------------------------------------
    # Cluster-size search: find the smallest (power-of-two × sparsity)
    # cluster that can train the model within a given time budget.
    # ------------------------------------------------------------------

    def _candidate_cluster_sizes(self):
        """Geometric progression of cluster sizes: sparsity_factor × 2^i."""
        return [self.sparsity_factor * 2**i for i in range(60)]

    def cluster_size_required(self, gpu, years):
        """Smallest N such that optimal parallelism finishes within <years>."""
        min_N = self.chinchilla_optimal_compute_flop / (
            years * SECONDS_IN_YEAR * gpu.flop_per_s
        )
        for N in self._candidate_cluster_sizes():
            if N < min_N:
                continue

            for ZeRO_stage in range(4):
                self.zero_stage = 3 - ZeRO_stage
                self.optimal_parallelism(gpu, N)
                if self.record.best_time_sec / SECONDS_IN_YEAR < years:
                    return N
        return 0

    def cluster_size_more(self, gpu, years, alpha):
        """Smallest N where a sub-optimal config (within alpha) meets the target."""
        min_N = self.chinchilla_optimal_compute_flop / (
            years * SECONDS_IN_YEAR * gpu.flop_per_s
        )
        for N in self._candidate_cluster_sizes():
            if N < min_N:
                continue
            self.optimal_parallelism_sub(gpu, N, alpha)
            if self.second_record.best_time_sec / SECONDS_IN_YEAR < years:
                return N
        return 0
