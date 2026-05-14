from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from itertools import product

import math
from scaling.gpu import GPU
from scaling.llm import LLM
from scaling.gpu_imp import (
    V100_SXM2,
    A100,
    H100_SXM5,
    B100_SXM5,
    TPUv4,
    TPUv5p
)
from scaling.util import (
    SECONDS_IN_YEAR,
)

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    plt.style.use("seaborn-v0_8-bright")
    plt.rcParams["font.size"] = 24
    #plt.figure(figsize=(3, 6))#, facecolor="w")
    
    plt.figure(figsize=(3, 6))
    fig, ax = plt.subplots()


    overlap_TP = 1
    overlap_PP = 1
    overlap_DP = 0
    
    d_model_min = 768 * 2
    d_model_max = d_model_min * 16
    
    # d_model_min = 1536
    # d_model_max = d_model_min * 128 * 4
    # d_model_list = sorted(
    #     [
    #         f * 2**i
    #         for (f, i) in product(range(1, 17, 2), range(11, 22))
    #         if f * 2**i >= d_model_min and f * 2**i <= d_model_max
    #     ]
    # )

    d_model_list0 = [
        f * 2**i
        for (f, i) in product(range(0, 16, 2), range(8, 20))
        if f * 2**i >= d_model_min and f * 2**i <= d_model_max
    ]
    
    d_model_list = sorted(list(set(d_model_list0)))
    

    print(d_model_list)
    
    seq_len = 2048
    interleaving = True
    consider_zero_bubble_pp = True

    gpu = H100_SXM5
    loss_list = []
    carbon_list3 = []
    num_list = []
    para_list3 = []
    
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

            op_carbon = gpu.get_operational_carbon(llm.record.utilization_opt, llm.record.best_time_sec / SECONDS_IN_YEAR)
            emb_carbon = gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR)
            total_carbon = (op_carbon + emb_carbon) * result
            print(op_carbon / (op_carbon + emb_carbon))
            carbon_list3.append(float(total_carbon/1e6))
            loss_list.append(round(llm.loss, 2))
            num_list.append(result)
            #para_list.append(round(math.log10(llm.N_param), 2))
            para_list3.append(llm.N_param)
            
            if llm.record.utilization_opt < 0.1:
                break
    plt.plot(carbon_list3, loss_list, '-', alpha=1, label="H100", color="0.4")
    #plt.scatter(carbon_list, loss_list, color="0.4")
    
    print("\nH100")
    print(loss_list)
    print(num_list)
    print(carbon_list3)
    print(para_list3)
    
        
    def p2c(x):
        index = -1
        for i in range(len(para_list3)):
            if (para_list3[i] == x).any():
                index = i
                break
        return carbon_list3[index]

    def c2p(x):
        index = -1
        for i in range(len(carbon_list3)):
            if (carbon_list3[i] == x).any():
                index = i
                break
        return para_list3[index]

    gpu = A100
    loss_list = []
    carbon_list = []
    num_list = []
    para_list = []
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

            op_carbon = gpu.get_operational_carbon(llm.record.utilization_opt, llm.record.best_time_sec / SECONDS_IN_YEAR)
            emb_carbon = gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR)
            total_carbon = (op_carbon + emb_carbon) * result
            print(op_carbon / (op_carbon + emb_carbon))

            carbon_list.append(float(total_carbon/1e6))
            loss_list.append(round(llm.loss, 2))
            num_list.append(result)
            para_list.append(round(math.log10(llm.N_param), 2))


            if llm.record.utilization_opt < 0.1:
                break

    plt.plot(carbon_list, loss_list, '-.', alpha=1, label="A100", color="0.2")
    #plt.scatter(carbon_list, loss_list, color="0.2")

    print("\nA100")
    print(loss_list)
    print(num_list)
    print(carbon_list)
    print(para_list)
    
    gpu = V100_SXM2
    loss_list = []
    carbon_list = []
    num_list = []
    para_list = []
    
    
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

            op_carbon = gpu.get_operational_carbon(llm.record.utilization_opt, llm.record.best_time_sec / SECONDS_IN_YEAR)
            emb_carbon = gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR)
            total_carbon = (op_carbon + emb_carbon) * result
            print(op_carbon / (op_carbon + emb_carbon))
            
            carbon_list.append(float(total_carbon/1e6))
            loss_list.append(round(llm.loss, 2))
            num_list.append(result)
            para_list.append(round(math.log10(llm.N_param), 2))
            
            if llm.record.utilization_opt < 0.1:
                break

    plt.plot(carbon_list, loss_list, '-', alpha=1, label="V100", color="0.0")
    #plt.scatter(carbon_list, loss_list, color="0.0")
    
    print("\nV100")
    print(loss_list)
    print(num_list)
    print(carbon_list)
    print(para_list)
    
    
    gpu = B100_SXM5
    loss_list = []
    carbon_list = []
    num_list = []
    para_list = []
    
    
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

            op_carbon = gpu.get_operational_carbon(llm.record.utilization_opt, llm.record.best_time_sec / SECONDS_IN_YEAR)
            emb_carbon = gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR)
            total_carbon = (op_carbon + emb_carbon) * result
            print(op_carbon / (op_carbon + emb_carbon))
            
            carbon_list.append(float(total_carbon/1e6))
            loss_list.append(round(llm.loss, 2))
            num_list.append(result)
            para_list.append(round(math.log10(llm.N_param), 2))
            
            if llm.record.utilization_opt < 0.1:
                break

    plt.plot(carbon_list, loss_list, '--', alpha=1, label="B100", color="0.6")
    #plt.scatter(carbon_list, loss_list, color="0.6")
    
    print("\nB100")
    print(loss_list)
    print(num_list)
    print(carbon_list)
    print(para_list)
    
    
    
    
    
    
    gpu = TPUv4
    loss_list = []
    carbon_list = []
    num_list = []
    para_list = []
    
    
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

            op_carbon = gpu.get_operational_carbon(llm.record.utilization_opt, llm.record.best_time_sec / SECONDS_IN_YEAR)
            emb_carbon = gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR)
            total_carbon = (op_carbon + emb_carbon) * result
            print(op_carbon / (op_carbon + emb_carbon))
            
            carbon_list.append(float(total_carbon/1e6))
            loss_list.append(round(llm.loss, 2))
            num_list.append(result)
            para_list.append(round(math.log10(llm.N_param), 2))
            
            if llm.record.utilization_opt < 0.1:
                break

    plt.plot(carbon_list, loss_list, '-.', alpha=1, label="TPUv4", color="0.8")
    #plt.scatter(carbon_list, loss_list, color="0.4")
    
    print("\nTPUv4")
    print(loss_list)
    print(num_list)
    print(carbon_list)
    print(para_list)
    
    
    
    gpu = TPUv5p
    loss_list = []
    carbon_list = []
    num_list = []
    para_list = []
    
    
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

            op_carbon = gpu.get_operational_carbon(llm.record.utilization_opt, llm.record.best_time_sec / SECONDS_IN_YEAR)
            emb_carbon = gpu.get_embodied_carbon(llm.record.best_time_sec / SECONDS_IN_YEAR)
            total_carbon = (op_carbon + emb_carbon) * result
            print(op_carbon / (op_carbon + emb_carbon))
            
            carbon_list.append(float(total_carbon/1e6))
            loss_list.append(round(llm.loss, 2))
            num_list.append(result)
            para_list.append(round(math.log10(llm.N_param), 2))
            
            if llm.record.utilization_opt < 0.1:
                break

    plt.plot(carbon_list, loss_list, alpha=1, label="TPUv5p", color="0.92")
    #plt.scatter(carbon_list, loss_list, color="0.5")
    
    print("\nTPUv5p")
    print(loss_list)
    print(num_list)
    print(carbon_list)
    print(para_list)
       
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    plt.xscale("log")
    plt.yscale("log")
    



    
    import matplotlib.ticker as mticker

    formatter = mticker.ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_minor_formatter(formatter)
    from matplotlib.ticker import FormatStrFormatter
    ax.yaxis.set_major_formatter(FormatStrFormatter("% 1.1f"))
    #ax.yaxis.set_minor_formatter(FormatStrFormatter("% 1.1f"))
    
    ax.grid(axis="y", which="both")
    ax.grid(axis="x")
    
    plt.xlabel(f"carbon (tCO2e)")
    plt.xlim(10**-6, 10**4)
    plt.ylabel("loss")
    plt.ylim(0.96, 4)
    #plt.legend()
    #secax = ax.secondary_xaxis('top', functions=(c2p, p2c))
    #secax.set_xlabel('parameter count')
    
    plt.legend(
        #loc='upper center', 
        #bbox_to_anchor=(1, 1),
        #ncol=3,             # Use 2 columns
        fontsize='small',   # Reduce font size
        labelspacing=0.1,   # Reduce vertical spacing
        handlelength=1,   # Reduce handle length
        borderpad=0.1,      # Reduce internal padding
        columnspacing=0.1  # Reduce column spacing
    )

    
    # plt.title("FLOP utilization rates of training runs of given sizes")
    plt.savefig(
        "carbon_scaling_laws2.pdf",
        bbox_inches="tight",
        dpi=600,
        pad_inches=0,
    )
