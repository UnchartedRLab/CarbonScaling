from itertools import product
from math import log10, ceil
from scaling.util import SECONDS_IN_YEAR, closest
from scaling.llm import LLM
from scaling.gpu_imp import H100_SXM5, A100, H800_SXM5, TPUv4

if __name__ == "__main__":

    overlap_TP = 1
    overlap_PP = 1
    overlap_DP = 0
    d_model_min = 768
    d_model_max = d_model_min * 64

    d_model_temp = [
        f * 2**i
        for (f, i) in product(range(0, 16, 2), range(8, 20))
        if f * 2**i >= d_model_min and f * 2**i <= d_model_max
    ]

    d_model_list = sorted(list(set(d_model_temp)))

    print(d_model_list)
    seq_len = 2048
    interleaving = True
    consider_zero_bubble_pp = True

    gpu = TPUv4
    loss_list = []
    carbon_list1 = []
    model_para = []
    gpu_num = []

    for d_model in d_model_list:

        llm = LLM(
            d_model=d_model,
            overlap_TP=overlap_TP,
            overlap_PP=overlap_PP,
            overlap_DP=overlap_DP,
            seq_len=seq_len,
            interleaving=interleaving,
            zero_bubble=consider_zero_bubble_pp,
            recompute_activation=False,
            dense=False,
        )

        result = llm.cluster_size_required(gpu, years=0.25)

        print(
            f"d_model: {d_model}, para: {llm.N_param/10**9:.2f}B, best: {llm.record.best_time_sec/SECONDS_IN_YEAR:.2f} years, gpu_num: {result}"
        )