from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from itertools import product
from math import log10
from scaling.gpu import GPU
from scaling.llm import LLM
from scaling.util import SECONDS_IN_YEAR
from scaling.gpu_imp import V100_SXM2, A100, H100_SXM5, B100_SXM5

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

    d_model = 10240
    seq_len = 2048
    interleaving = True
    consider_zero_bubble_pp = True

    operational_list = []
    embodied_list = []
    cpu_number = []
    gpu_list = [B100_SXM5]
    for gpu in gpu_list:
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
        op_carbon = (
            gpu.get_operational_carbon_CI(
                llm.record.utilization_opt,
                llm.record.best_time_sec / SECONDS_IN_YEAR,
                678.76,
            )
            * result
        )
        operational_list.append(op_carbon / 1e6)

        op_carbon = (
            gpu.get_operational_carbon_CI(
                llm.record.utilization_opt,
                llm.record.best_time_sec / SECONDS_IN_YEAR,
                323.05,
            )
            * result
        )
        operational_list.append(op_carbon / 1e6)

        op_carbon = (
            gpu.get_operational_carbon_CI(
                llm.record.utilization_opt,
                llm.record.best_time_sec / SECONDS_IN_YEAR,
                2.73,
            )
            * result
        )
        operational_list.append(op_carbon / 1e6)

        emb_carbon = (
            gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR) * result
        )

        for index in range(3):
            embodied_list.append(emb_carbon / 1e6)

        # cpu_number.append(result)
        # print(
        #     f"{result}, {op_carbon}, {emb_carbon}, {op_carbon/result}, {emb_carbon/result}, {log10(llm.N_param)}, {log10(llm.chinchilla_optimal_compute_flop)}"
        # )

    import numpy as np

    p = 0
    for i in range(3):
        operational_list[i] = operational_list[i]  # / cpu_number[i]
        embodied_list[i] = embodied_list[i]  # / cpu_number[i]
        print(p / (operational_list[i] + embodied_list[i]))
        p = embodied_list[i] + operational_list[i]
        print(embodied_list[i] / (embodied_list[i] + operational_list[i]))

    carbon_counts = {
        "oper": np.array(operational_list),
        "embo": np.array(embodied_list),
    }
    gpu_tupe = ("as-s1", "us-e5", "eu-n2")
    bottom = np.zeros(3)

    bar_colors = ["black", "lightgray"]

    for boolean, carbon in carbon_counts.items():
        if boolean == "oper":
            color = bar_colors[1]
        else:
            color = bar_colors[0]
        p = ax.bar(gpu_tupe, carbon, 0.5, label=boolean, color=color, bottom=bottom)
        bottom += carbon

    # for boolean, carbon in carbon_counts.items():
    #     p = ax.bar(gpu_tupe, carbon, 0.5, label=boolean, bottom=bottom)
    #     bottom += carbon

    ax.set_ylabel(r"carbon (tCO$_2$e)")
    ax.grid(axis="y", which="both")
    ax.set_ylim(0, 1.5)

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

    plt.savefig(
        "carbon_CI_comparison.pdf",
        bbox_inches="tight",
        dpi=600,
        pad_inches=0,
    )
