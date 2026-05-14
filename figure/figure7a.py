from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from itertools import product
from math import log10, ceil
from scaling.util import SECONDS_IN_YEAR, closest
from scaling.llm import LLM
from scaling.gpu_imp import (
    B100_SXM5,
    B100_SXM5_a,
)

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    plt.style.use("seaborn-v0_8-colorblind")
    plt.rcParams["font.size"] = 24
    plt.figure(figsize=(3, 6))
    fig, ax = plt.subplots()

    overlap_TP = 1
    overlap_PP = 1
    overlap_DP = 0
    # d_model_min = 192

    d_model_min = 768 * 2
    d_model_max = d_model_min * 16

    d_model_list0 = [
        f * 2**i
        for (f, i) in product(range(0, 16, 2), range(8, 20))
        if f * 2**i >= d_model_min and f * 2**i <= d_model_max
    ]

    d_model_list = sorted(list(set(d_model_list0)))

    seq_len = 2048
    interleaving = True
    consider_zero_bubble_pp = True

    gpu = B100_SXM5
    loss_list = []
    carbon_list1 = []
    for d_model in d_model_list:
        llm = LLM(
            d_model,
            overlap_TP,
            overlap_PP,
            overlap_DP,
            seq_len,
            interleaving,
            consider_zero_bubble_pp,
            False,
        )

        result = llm.cluster_size_required(gpu, years=0.25)

        if result == 0:
            break
        else:
            time = llm.record.best_time_sec / SECONDS_IN_YEAR
            op_carbon = (
                gpu.get_operational_carbon(
                    llm.record.utilization_opt,
                    time,
                )
                * result
            )
            # print(log10(llm.N_param))
            emb_carbon = gpu.get_embodied_carbon(time) * result
            total_carbon = op_carbon + emb_carbon

            carbon_list1.append(float(total_carbon / 1e6))
            loss_list.append(llm.loss)

            if llm.record.utilization_opt < 0.01:
                break
    ax.plot(
        carbon_list1,
        loss_list,
        linestyle="-",
        linewidth=2,
        c="black",
        alpha=1,
        label="us-e5",
    )

    print(carbon_list1)
    gpu = B100_SXM5
    loss_list = []
    carbon_list1 = []
    for d_model in d_model_list:
        llm = LLM(
            d_model,
            overlap_TP,
            overlap_PP,
            overlap_DP,
            seq_len,
            interleaving,
            consider_zero_bubble_pp,
            False,
        )

        result = llm.cluster_size_required(gpu, years=0.25)

        if result == 0:
            break
        else:
            time = llm.record.best_time_sec / SECONDS_IN_YEAR
            op_carbon = (
                gpu.get_operational_carbon_CI(llm.record.utilization_opt, time, 678.76)
                * result
            )
            # print(log10(llm.N_param))
            emb_carbon = gpu.get_embodied_carbon(time) * result
            total_carbon = op_carbon + emb_carbon

            carbon_list1.append(float(total_carbon / 1e6))
            loss_list.append(llm.loss)

            if llm.record.utilization_opt < 0.01:
                break
    ax.plot(
        carbon_list1,
        loss_list,
        linestyle="--",
        linewidth=2,
        c="dimgray",
        alpha=1,
        label="as-s1",
    )
    # ax.scatter(carbon_list, loss_list)
    # print(carbon_list)

    # gpu = B100_SXM5_a
    # loss_list = []
    # carbon_list = []
    # for d_model in d_model_list:
    #     llm = LLM(
    #         d_model,
    #         overlap_TP,
    #         overlap_PP,
    #         overlap_DP,
    #         seq_len,
    #         interleaving,
    #         consider_zero_bubble_pp,
    #         False,
    #     )

    #     result = llm.cluster_size_required(gpu, years=0.25)

    #     if result == 0:
    #         break
    #     else:
    #         time = llm.record.best_time_sec / SECONDS_IN_YEAR
    #         op_carbon = (
    #             gpu.get_operational_carbon(
    #                 llm.record.utilization_opt,
    #                 time,
    #             )
    #             * result
    #         )

    #         emb_carbon = gpu.get_embodied_carbon(time) * result
    #         total_carbon = op_carbon + emb_carbon

    #         carbon_list.append(total_carbon/1000)
    #         loss_list.append(llm.loss)

    #         if llm.record.utilization_opt < 0.1:
    #             break
    # ax.plot(
    #     carbon_list,
    #     loss_list,
    #     linestyle="dotted",
    #     linewidth=2,
    #     c='gray',
    #     alpha=1,
    #     label=r"low $P_{static}$",
    # )
    # ax.scatter(carbon_list, loss_list)
    # print(carbon_list)
    print(carbon_list1)

    gpu = B100_SXM5
    loss_list = []
    carbon_list1 = []
    for d_model in d_model_list:
        llm = LLM(
            d_model,
            overlap_TP,
            overlap_PP,
            overlap_DP,
            seq_len,
            interleaving,
            consider_zero_bubble_pp,
            False,
        )

        result = llm.cluster_size_required(gpu, years=0.25)

        if result == 0:
            break
        else:
            time = llm.record.best_time_sec / SECONDS_IN_YEAR
            op_carbon = (
                gpu.get_operational_carbon_CI(llm.record.utilization_opt, time, 2.73)
                * result
            )
            # print(log10(llm.N_param))
            emb_carbon = gpu.get_embodied_carbon(time) * result
            total_carbon = op_carbon + emb_carbon

            carbon_list1.append(float(total_carbon / 1e6))
            loss_list.append(llm.loss)

            if llm.record.utilization_opt < 0.01:
                break
    ax.plot(
        carbon_list1,
        loss_list,
        linestyle="-",
        linewidth=2,
        c="lightgray",
        alpha=1,
        label="eu-n2",
    )
    print(carbon_list1)

    ax.set_xscale("log")
    ax.set_yscale("log")

    import matplotlib.ticker as mticker

    formatter = mticker.ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_minor_formatter(formatter)
    from matplotlib.ticker import FormatStrFormatter

    ax.yaxis.set_major_formatter(FormatStrFormatter("% 1.1f"))

    ax.set_xlabel(r"carbon (gCO$_2$e)")
    # ax.set_xlim(10**0, 10**10)
    ax.set_ylabel("loss")
    ax.set_ylim(0.95, 4)

    ax.grid(axis="y", which="both")
    ax.grid(axis="x")

    plt.legend(
        # loc='upper center',
        # bbox_to_anchor=(1, 1),
        # ncol=2,             # Use 2 columns
        fontsize="small",  # Reduce font size
        labelspacing=0.1,  # Reduce vertical spacing
        handlelength=1.5,  # Reduce handle length
        borderpad=0.1,  # Reduce internal padding
        columnspacing=0.1,  # Reduce column spacing
    )

    # plt.title("FLOP utilization rates of training runs of given sizes")
    plt.savefig(
        "carbon_scaling_CI.pdf",
        bbox_inches="tight",
        dpi=600,
        pad_inches=0,
    )
