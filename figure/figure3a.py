import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42
    plt.style.use("seaborn-v0_8-colorblind")
    plt.rcParams["font.size"] = 24
    plt.figure(figsize=(3, 6))
    fig, ax = plt.subplots()

    LLM_name = ['MoE', 'BLM', 'DP3', 'PLM', 'LlM3']
    measure = [0.16, 1.08, 2.67, 7.37, 31.0]
    reg = [0.13, 0.96, 3.8, 16.8, 48.5]
    LLMC = [0.15, 1.21, 3.2, 12.5, 43.8]
    SC = [0.16, 1.07, 2.74, 7.5, 30.5]



    ax.bar(LLM_name, measure, color='lightgray', edgecolor='lightgray', alpha=1, label="label")
    plt.scatter(LLM_name, reg, s=25, c="gray", label="reg")
    plt.scatter(LLM_name, LLMC, s=25, c="lightgray", label="LLMC")
    plt.scatter(LLM_name, SC, s=50, c="black", label="SC")

    #ax.plot(param_list, reg_list, linestyle="--", linewidth=4, c="lightgray", alpha=1, label="reg")
    #ax.plot(param_list, LLM_list, linestyle="-.", linewidth=4, c="gray", alpha=1, label="LLMC")
    #ax.plot(param_list, CS_list, linestyle="-", linewidth=2, c="dimgray", alpha=1, label="CS")

    #ax.set_xscale("log")
    ax.set_yscale("log")

    #ax.set_xlabel(r"parameter #")
    #ax.set_xlim(10**7, 10**10)
    ax.set_ylabel(r"million GPU-hours")
    ax.set_ylim(10**-1, 10**2.4)

    ax.grid(axis="y", which="major")

    plt.legend(
        #loc='upper center', 
        #bbox_to_anchor=(1, 1),
        #ncol=3,             # Use 2 columns
        #fontsize='small',   # Reduce font size
        labelspacing=0.1,   # Reduce vertical spacing
        handlelength=1.5,   # Reduce handle length
        borderpad=0.1,      # Reduce internal padding
        columnspacing=0.1  # Reduce column spacing
    )
    # plt.title("FLOP utilization rates of training runs of given sizes")
    plt.savefig(
        "calib_gpu_all.pdf",
        bbox_inches="tight",
        dpi=600,
        pad_inches=0,
    )