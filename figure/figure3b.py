from itertools import product
from math import log10
import matplotlib.pyplot as plt

if __name__ == "__main__":

    plt.rcParams["pdf.fonttype"] = 42
    plt.style.use("seaborn-v0_8-colorblind")
    plt.rcParams["font.size"] = 24
    plt.figure(figsize=(3, 6))
    fig, ax = plt.subplots()

    import numpy as np

    carbon_counts = {
        "embo": np.array([11.2, 9.96, 12.55, 11.10]),
        "oper": np.array([39.3, 34.93, 44.03, 38.94]),
    }

    gpu_tupe = ("label", "reg", "LLMC", "CS")
    bottom = np.zeros(4)

    bar_colors = ["black", "lightgray"]

    for boolean, carbon in carbon_counts.items():
        if boolean == "oper":
            color = bar_colors[1]
        else:
            color = bar_colors[0]
        p = ax.bar(gpu_tupe, carbon, 0.5, label=boolean, color=color, bottom=bottom)
        bottom += carbon

    ax.set_ylabel(r"carbon (tCO$_2$eq)")
    ax.grid(axis="y")
    ax.set_ylim(0, 69)

    plt.legend(
        # loc='upper center',
        # bbox_to_anchor=(1, 1),
        ncol=2,  # Use 2 columns
        fontsize="small",  # Reduce font size
        labelspacing=0.1,  # Reduce vertical spacing
        handlelength=1.5,  # Reduce handle length
        borderpad=0.1,  # Reduce internal padding
        columnspacing=0.1,  # Reduce column spacing
    )

    plt.savefig(
        "calib_gpu_carb.pdf",
        bbox_inches="tight",
        dpi=600,
        pad_inches=0,
    )
