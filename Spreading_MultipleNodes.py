import os
import random
from typing import List, Tuple, Dict, Set

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm
import multiprocessing
from openpyxl import Workbook

trials = 100      
max_steps = 500   
K_VALUES = range(21, 51)  

networks = [
        "bio-celegans", 
        "bio-celegans-dir", 
        "bio-diseasome", 
        "bio-yeast", 
        "ca-netscience", 
        "econ-wm1", 
        "econ-wm2", 
        "econ-wm3", 
        "inf-euroroad", 
        "inf-power", 
        "inf-USAir97", 
        "power-494-bus", 
        "power-662-bus", 
        "power-685-bus", 
        "power-bcspwr09", 
        "road-euroroad", 
        "soc-wiki-Vote", 
        "aves-songbird-social", 
        "aves-weaver-social", 
        "aves-wildbird-network", 
        "aves-wildbird-network-1", 
        "aves-wildbird-network-2", 
        "aves-wildbird-network-3", 
        "bn-fly-drosophila_medulla_1", 
        "bn-macaque-rhesus_brain_1", 
        "bn-mouse_brain_1", 
        "bn-mouse_visual-cortex_2", 
        "ca-Erdos992", 
        "eco-florida", 
        "eco-foodweb-baydry", 
        "econ-mahindas", 
        "ENZYMES_g295", 
        "ENZYMES_g296", 
        "ENZYMES_g297", 
        "fb-pages-food", 
        "inf-openflights", 
        "insecta-ant-colony2", 
        "insecta-ant-colony2-day12", 
        "insecta-ant-colony3-day14", 
        "insecta-ant-colony3-day30", 
        "insecta-ant-colony5", 
        "insecta-ant-colony5-day14", 
        "insecta-ant-colony6-day26", 
        "mammalia-dolphin-florida-forage", 
        "mammalia-voles-bhp-trapping", 
        "mammalia-voles-bhp-trapping-22", 
        "mammalia-voles-bhp-trapping-23", 
        "mammalia-voles-kcs-trapping", 
        "mammalia-voles-kcs-trapping-25", 
        "mammalia-voles-kcs-trapping-27", 
        "mammalia-voles-plj-trapping", 
        "mammalia-voles-plj-trapping-27", 
        "power-1138-bus", 
        "power-bcspwr10", 
        "power-eris1176", 
        "power-US-Grid", 
        "reptilia-tortoise-network-bsv", 
        "reptilia-tortoise-network-fi-2012", 
        "rt-twitter-copen", 
        "rt_alwefaq", 
        "rt_assad", 
        "rt_bahrain", 
        "rt_damascus", 
        "rt_dash", 
        "rt_gop", 
        "rt_islam", 
        "rt_israel", 
        "rt_lebanon", 
        "rt_libya", 
        "rt_obama", 
        "rt_occupy", 
        "rt_occupywallstnyc", 
        "rt_oman", 
        "rt_p2", 
        "rt_tlot", 
        "rt_uae", 
        "rt_voteonedirection", 
        "socfb-nips-ego", 
        "socfb-Reed98", 
        "tech-routers-rf", 
    ]


def Load_Graph(path: str) -> nx.Graph:
    df = pd.read_csv(path, header=None)
    edges = list(zip(df.iloc[:, 0], df.iloc[:, 1]))
    G = nx.Graph()
    G.add_edges_from(edges)
    return G

def Run_SIR_MultiSource(
    graph: nx.Graph,
    sources: Set[int],
    beta: float,
    gamma: float,
    max_steps: int = max_steps
) -> Tuple[float, int]:
    status = {node: 'S' for node in graph.nodes}
    for source in sources:
        if source in status:
            status[source] = 'I'
    time = 0
    while time < max_steps:
        new_status = {node: status[node] for node in graph.nodes}  
        to_infect = set()

        for node in graph.nodes:
            if status[node] == 'I':
                for nbr in graph.neighbors(node):
                    if status[nbr] == 'S' and random.random() < beta:
                        to_infect.add(nbr)
                if random.random() < gamma:
                    new_status[node] = 'R'

        for nbr in to_infect:
            new_status[nbr] = 'I'

        status = new_status
        time += 1

        infected_count = sum(1 for s in status.values() if s == 'I')
        if infected_count == 0:
            break

    total_removed = sum(1 for s in status.values() if s == 'R')
    ratio = total_removed / graph.number_of_nodes()
    return ratio, time


def Read_Rankings(
    rank_dir_base: str,
    network_name: str,
    index: int
) -> Dict[str, List[int]]:
    folder_path = os.path.join(rank_dir_base, f"{index}_KCC")
    excel_path = os.path.join(folder_path, f"{network_name}.xlsx")

    if not os.path.exists(excel_path):
        tqdm.write(f"Worning: {excel_path} don't existing!")
        return {}

    try:
        df_rank = pd.read_excel(excel_path, sheet_name='Rank', engine='openpyxl')
    except Exception as e:
        tqdm.write(f"{excel_path}, {e}")
        return {}

    algorithms = [col for col in df_rank.columns[1:] if not col.startswith("Unnamed")]
    node_ids = df_rank.iloc[:, 0].tolist()

    algo_to_top_k_ids = {}
    for algo in algorithms:
        rank_dict = dict(zip(node_ids, df_rank[algo]))
        top_k_list = []
        for k in K_VALUES:
            top_k_nodes = [n for n, r in rank_dict.items() if r <= k]
            top_k_list.append(top_k_nodes)
        algo_to_top_k_ids[algo] = top_k_list

    return algo_to_top_k_ids

    
def save_results(path: str, ratio_data: dict, time_data: dict, beta: float, gamma: float) -> None:
    workbook = Workbook()

    ws_ratio = workbook.create_sheet("Ratio")
    algos = list(ratio_data.keys())
    max_k = max(len(v) for v in ratio_data.values())
    header = ["Algorithm"] + [f"k={i+1}" for i in range(max_k)]
    ws_ratio.append(header)
    for algo in algos:
        ws_ratio.append([algo] + ratio_data[algo])

    ws_time = workbook.create_sheet("Time")
    ws_time.append(header)
    for algo in algos:
        ws_time.append([algo] + time_data[algo])

    ws_params = workbook.create_sheet("Parameters")
    ws_params.append(["Parameter", "Value"])
    ws_params.append(["Beta", beta])
    ws_params.append(["Gamma", gamma])

    if "Sheet" in workbook.sheetnames:
        del workbook["Sheet"]

    workbook.save(path)
    
def process_single_task_parallel(
    network_name: str,
    folder_path: str,
    results_dir: str,
    rank_dir_base: str,
    index: int
) -> None:
    tqdm.write(f"{network_name}（index={index}）...")

    input_csv = os.path.join(folder_path, "Graph.csv")
    if not os.path.exists(input_csv):
        tqdm.write(f"Worning: {input_csv} don't existing")
        return

    try:
        G = Load_Graph(input_csv)
    except Exception as e:
        tqdm.write(f"{input_csv}, {e}")
        return

    is_connected = nx.is_connected(G)
    tqdm.write(f"Doing {network_name}（index={index}）, Network {'Connected' if is_connected else 'Non-connected'}")

    degrees = [d for _, d in G.degree()]
    k1 = np.mean(degrees)
    k2 = np.mean([d ** 2 for d in degrees])

    if abs(k2 - k1) < 1e-9:
        beta = 0.05  
        tqdm.write(f"Worning: {network_name}'s beta be setting 0.05")
    else:
        beta = k1 / (k2 - k1)

    gamma = 1.0

    algo_to_top_k_ids = Read_Rankings(rank_dir_base, network_name, index)
    if not algo_to_top_k_ids:
        tqdm.write(f"{index}  {network_name} ")
        return

    algo_to_ratios = {}
    algo_to_times = {}

    for algo, top_k_list in algo_to_top_k_ids.items():
        ratio_results, time_results = [], []
        for k, nodes in enumerate(top_k_list):
            if not nodes:
                ratio_results.append(np.nan)
                time_results.append(np.nan)
                continue
            ratios, times = [], []
            for _ in range(trials):
                ratio, t = Run_SIR_MultiSource(G, set(nodes), beta, gamma)
                ratios.append(ratio)
                times.append(t)
            ratio_results.append(np.mean(ratios))
            time_results.append(np.mean(times))
        algo_to_ratios[algo] = ratio_results
        algo_to_times[algo] = time_results

    output_dir = os.path.join(results_dir, f"{network_name}_Spreading")
    os.makedirs(output_dir, exist_ok=True)
    output_xlsx = os.path.join(output_dir, f"{index}_{network_name}.xlsx")
    save_results(output_xlsx, algo_to_ratios, algo_to_times, beta, gamma)

def process_wrapper(args):
    try:
        return process_single_task_parallel(*args)
    except Exception as e:
        tqdm.write(f"{args}, {e}")
        return None


def batch_process_main(
    root_dir: str,
    base_results_dir: str,
    rank_dir_base: str
) -> None:

    cpu_count = os.cpu_count()
    pool_size = cpu_count - 1 if cpu_count else 4
    tqdm.write(f"[INFO] : {pool_size}")

    result_subdir = "Result_SIR_BestBeta_TopK_2"
    results_dir = os.path.join(base_results_dir, result_subdir)
    os.makedirs(results_dir, exist_ok=True)

    tasks = []
    task_count = 0
    for network_name in networks:
        folder_path = os.path.join(root_dir, network_name)
        if not os.path.isdir(folder_path):
            tqdm.write(f"Worning: {folder_path} ")
            continue

        for index in range(1, 11):  
            task_count += 1
            tasks.append((network_name, folder_path, results_dir, rank_dir_base, index))

    tqdm.write(f"\n[INFO] Total Numbers: {task_count}")

    with multiprocessing.Pool(pool_size) as pool:
        for _ in tqdm(pool.imap_unordered(process_wrapper, tasks), total=task_count, desc="Total Numbers"):
            pass


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')  

    root_directory = r".\Data\Clean_Data\NoneSameDegree"
    results_directory = r".\Results\Results_Spreading"
    rank_directory = r".\Results\Results_Correlation"

    batch_process_main(root_directory, results_directory, rank_directory)