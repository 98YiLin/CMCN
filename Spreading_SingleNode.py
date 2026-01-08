import os
import random
import multiprocessing
from functools import partial
from typing import List, Tuple, Dict

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

trials = 100      
max_steps = 500   

def Load_Graph(path: str) -> nx.Graph:
    df = pd.read_csv(path)
    edges = list(zip(df.iloc[:, 0], df.iloc[:, 1]))
    G = nx.Graph()
    G.add_edges_from(edges)
    return G

def Get_Components(G: nx.Graph) -> Tuple[Dict[int, int], Dict[int, int]]:
    comps = list(nx.connected_components(G))
    node_to_comp: Dict[int, int] = {}
    comp_sizes: Dict[int, int] = {}
    for idx, comp in enumerate(comps):
        comp_sizes[idx] = len(comp)
        for node in comp:
            node_to_comp[node] = idx
    return node_to_comp, comp_sizes

def Run_SIR(
    graph: nx.Graph,
    source,
    beta: float,
    gamma: float,
    max_steps: int = max_steps
) -> Tuple[float, int]:
    status = {node: 'S' for node in graph.nodes}
    status[source] = 'I'
    time = 0
    while time < max_steps:
        new_status = status.copy()
        for node in graph.nodes:
            if status[node] == 'I':
                for nbr in graph.neighbors(node):
                    if status[nbr] == 'S' and random.random() < beta:
                        new_status[nbr] = 'I'
                if random.random() < gamma:
                    new_status[node] = 'R'
        status = new_status
        time += 1
        infected_count = sum(1 for s in status.values() if s == 'I')
        if infected_count == 0:
            break
    total_removed = sum(1 for s in status.values() if s == 'R')
    ratio = total_removed / graph.number_of_nodes()
    return ratio, time

def Simulate_Node(
    subgraph: nx.Graph,
    node,
    fraction: float,
    beta: float,
    gamma: float
) -> Tuple[List[float], List[float]]:
    sir_ratios, sir_times = [], []
    for _ in range(trials):
        r, t_sir = Run_SIR(subgraph, node, beta, gamma)
        sir_ratios.append(r * fraction)
        sir_times.append(t_sir * fraction)
    return sir_ratios, sir_times

def Save_Results(
    nodes: List,
    sir_ratio_data: List[List[float]],
    sir_time_data: List[List[float]],
    mean_f_data: List[List[float]],
    is_connected: bool,
    output_xlsx: str,
    beta: float,
    gamma: float
) -> None:

    sorted_indices = sorted(range(len(nodes)), key=lambda i: nodes[i])
    nodes_sorted = [nodes[i] for i in sorted_indices]
    sir_ratio_sorted = [sir_ratio_data[i] for i in sorted_indices]
    sir_time_sorted = [sir_time_data[i] for i in sorted_indices]
    mean_f_sorted = [mean_f_data[i] for i in sorted_indices]

    df_sir_ratio = pd.DataFrame(sir_ratio_sorted, index=nodes_sorted)
    df_sir_time = pd.DataFrame(sir_time_sorted, index=nodes_sorted)

    df_mean = pd.DataFrame(
        mean_f_sorted,
        columns=['Node', 'Mean_SIR_Ratio', 'Mean_SIR_Time', 'F']
    )

    ratio_col = df_mean['Mean_SIR_Ratio']
    ratio_min = ratio_col.min()
    ratio_max = ratio_col.max()

    ratio_normalized = np.where(
        ratio_max == ratio_min,
        1.0,
        (ratio_col - ratio_min) / (ratio_max - ratio_min)
    )

    time_col = df_mean['Mean_SIR_Time']
    time_min = time_col.min()
    time_max = time_col.max()
    
    time_normalized = np.where(
        time_max == time_min,
        1.0,
        (time_col - time_min) / (time_max - time_min)
    )

    df_mean['Importance'] = 0.5 * ratio_normalized + 0.5 * time_normalized

    df_ratio_avg = (
        df_sir_ratio.mean(axis=1)
        .reset_index()
        .rename(columns={'index': 'Node', 0: 'SIR_Ratio'})
    )
    df_time_avg = (
        df_sir_time.mean(axis=1)
        .reset_index()
        .rename(columns={'index': 'Node', 0: 'SIR_Time'})
    )

    param_info = pd.DataFrame({
        "Parameter": ["Beta", "Gamma"],
        "Value": [beta, gamma]
    })

    with pd.ExcelWriter(output_xlsx) as writer:
        df_ratio_avg.to_excel(writer, sheet_name="Ratio", index=False)
        df_time_avg.to_excel(writer, sheet_name="Time", index=False)
        df_sir_ratio.to_excel(writer, sheet_name="SIR_Ratio_100")
        df_sir_time.to_excel(writer, sheet_name="SIR_Time_100")
        param_info.to_excel(writer, sheet_name="Parameters", index=False)
        if is_connected:
            df_mean.to_excel(writer, sheet_name="Mean", index=False)
        else:
            df_mean.to_excel(writer, sheet_name="Mean(F)", index=False)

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


def process_single_folder(
    folder_path: str,
    results_dir: str
) -> None:
    input_csv = os.path.join(folder_path, "Graph.csv")
    if not os.path.exists(input_csv):
        print(f"Worning: {input_csv} don't existing!")
        return

    folder_name = os.path.basename(folder_path)
    output_xlsx = os.path.join(results_dir, f"Results_{folder_name}.xlsx")

    G = Load_Graph(input_csv)
    is_connected = nx.is_connected(G)
    print(f"Network{folder_name}, {'Connected' if is_connected else 'Non-connected'}")

    degrees = [d for n, d in G.degree()]
    k1 = np.mean(degrees)
    k2 = np.mean([d ** 2 for d in degrees])

    if abs(k2 - k1) < 1e-9:
        beta = 0.0 
        print(f"Worning: {folder_name}'s beta be setting 0")
    else:
        beta = k1 / (k2 - k1)

    gamma = 1.0  

    node_to_comp, comp_sizes = Get_Components(G)
    total_nodes = G.number_of_nodes()
    sir_ratio_data, sir_time_data, mean_f_data = [], [], []

    for node in tqdm(G.nodes, desc=f"{folder_name}"):
        comp_id = node_to_comp[node]
        subgraph = G.subgraph([n for n in G.nodes if node_to_comp[n] == comp_id])
        fraction = comp_sizes[comp_id] / total_nodes
        ratios, times_sir = Simulate_Node(subgraph, node, fraction, beta, gamma)
        sir_ratio_data.append(ratios)
        sir_time_data.append(times_sir)
        mean_f_data.append([
            node,
            np.mean(ratios),
            np.mean(times_sir),
            fraction
        ])

    Save_Results(list(G.nodes), sir_ratio_data, sir_time_data, mean_f_data, is_connected, output_xlsx, beta, gamma)
    print(f"Done {folder_name}, saved at {output_xlsx}")

def batch_process_main(root_dir: str, base_results_dir: str) -> None:
    cpu_count = os.cpu_count()
    pool_size = cpu_count - 1 if cpu_count else 4  

    result_subdir = "Result_SIR_BestBeta_OneNode"
    results_dir = os.path.join(base_results_dir, result_subdir)
    os.makedirs(results_dir, exist_ok=True)

    tasks = []
    for folder_name in networks:
        folder_path = os.path.join(root_dir, folder_name)
        if os.path.isdir(folder_path):
            tasks.append((folder_path, results_dir))

    print(f"\n[INFO] Total Numbers: {len(tasks)}")
    print(f"[INFO] : {pool_size}")

    with multiprocessing.Pool(pool_size) as pool:
        pool.starmap(process_single_folder, tasks)

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')  

    root_directory = r".\Data\Clean_Data\NoneSameDegree"
    results_directory = r".\Results_Spreading"

    batch_process_main(root_directory, results_directory)