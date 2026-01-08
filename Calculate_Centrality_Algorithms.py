import os
import numpy as np
import networkx as nx
import pandas as pd
from math import comb
import itertools
from scipy.stats import kendalltau

def calculate_h_index(G):
    G_nodes = list(G.nodes())
    G_degree = dict(G.degree())
    h_index_dict = {}
    for node in G_nodes:
        neighbors = list(G.neighbors(node))
        neighbor_degrees = [G_degree[neighbor] for neighbor in neighbors]  
        neighbor_degrees.sort(reverse=True)  
        index_vector = [i for i in range(1, len(neighbor_degrees) + 1)]  
        
        h_index = 0
        for i in range(len(index_vector)):
            if neighbor_degrees[i] >= index_vector[i]:
                h_index += 1 
            else:
                break 
        h_index_dict[node] = h_index
    sorted_h_index_dict = dict(sorted(h_index_dict.items(), key=lambda item: (item[0], item[1])))
    return sorted_h_index_dict


def calculate_collective_influence(G, l=2):
    ci = {}
    G_copy = G.copy()  
    while G_copy.nodes():
        current_ci_values = {}
        for node in G_copy.nodes():
            ki = G_copy.degree(node)
            if ki == 0:
                current_ci_values[node] = 0
                continue
            boundary_nodes = set()  
            shortest_paths = nx.single_source_shortest_path_length(G_copy, node, cutoff=l)  
            for target, distance in shortest_paths.items():
                if distance == l:
                    boundary_nodes.add(target)
            if not boundary_nodes:
                current_ci_values[node] = 0
            else:
                ci_value = (ki - 1) * sum(G_copy.degree(n) - 1 for n in boundary_nodes)  
                current_ci_values[node] = ci_value
        max_ci_value = max(current_ci_values.values())
        nodes_with_max_ci = [node for node, value in current_ci_values.items() if value == max_ci_value]
        for node in nodes_with_max_ci:
            ci[node] = max_ci_value
            G_copy.remove_node(node)
    sorted_ci = dict(sorted(ci.items(), key=lambda item: (item[0], item[1])))
    return sorted_ci


def calculate_cycle_ratio(G):
    G_copy = G.copy()
    NodeNum = G_copy.number_of_nodes()  
    DEF_IMPOSSLEN = NodeNum + 1 
    SmallestCycles = set()
    NodeGirth = dict()
    CycLenDict = dict()
    CycleRatio = {}
    SmallestCyclesOfNodes = {} 
    Coreness = nx.core_number(G_copy)
    removeNodes =set()
    for i in G_copy.nodes():  
        SmallestCyclesOfNodes[i] = set()
        CycleRatio[i] = 0
        if G_copy.degree(i) <= 1 or Coreness[i] <= 1:
            NodeGirth[i] = 0
            removeNodes.add(i)
        else:
            NodeGirth[i] = DEF_IMPOSSLEN

    G_copy.remove_nodes_from(removeNodes)  
    NumNode = G_copy.number_of_nodes()  

    for i in range(3,G_copy.number_of_nodes()+2):
        CycLenDict[i] = 0
        
    def my_all_shortest_paths(G_copy, source, target):
        pred = nx.predecessor(G_copy, source)
        if target not in pred:
            raise nx.NetworkXNoPath(
                f"Target {target} cannot be reached" f"from given sources"
            )
        sources = {source}
        seen = {target}
        stack = [[target, 0]]
        top = 0
        while top >= 0:
            node, i = stack[top]
            if node in sources:
                yield [p for p, n in reversed(stack[: top + 1])]
            if len(pred[node]) > i:
                stack[top][1] = i + 1
                next = pred[node][i]
                if next in seen:
                    continue
                else:
                    seen.add(next)
                top += 1
                if top == len(stack):
                    stack.append([next, 0])
                else:
                    stack[top][:] = [next, 0]
            else:
                seen.discard(node)
                top -= 1

    def getSmallestCycles():
        NodeList = list(G_copy.nodes())
        NodeList.sort()
        curCyc = list()
        for ix in NodeList[:-2]:  
            if NodeGirth[ix] == 0:
                continue
            curCyc.append(ix)
            for jx in NodeList[NodeList.index(ix) + 1 : -1]:  
                if NodeGirth[jx] == 0:
                    continue
                curCyc.append(jx)
                if G_copy.has_edge(ix,jx):
                    for kx in NodeList[NodeList.index(jx) + 1:]:      
                        if NodeGirth[kx] == 0:
                            continue
                        if G_copy.has_edge(kx,ix):
                            curCyc.append(kx)
                            if G_copy.has_edge(kx,jx):
                                SmallestCycles.add(tuple(curCyc))
                                for i in curCyc:
                                    NodeGirth[i] = 3
                            curCyc.pop()
                curCyc.pop()
            curCyc.pop()
        ResiNodeList = []  
        for nod in NodeList:
            if NodeGirth[nod] == DEF_IMPOSSLEN:
                ResiNodeList.append(nod)
        if len(ResiNodeList) == 0:
            return
        else:
            visitedNodes = dict.fromkeys(ResiNodeList,set())
            for nod in ResiNodeList:
                if Coreness[nod] == 2 and NodeGirth[nod] < DEF_IMPOSSLEN:
                    continue
                for nei in list(G_copy.neighbors(nod)):
                    if Coreness[nei] == 2 and NodeGirth[nei] < DEF_IMPOSSLEN:
                        continue
                    if not nei in visitedNodes.keys() or not nod in visitedNodes[nei]:
                        visitedNodes[nod].add(nei)
                        if nei not in visitedNodes.keys():
                            visitedNodes[nei] = set([nod])
                        else:
                            visitedNodes[nei].add(nod)
                        if Coreness[nei] == 2 and NodeGirth[nei] < DEF_IMPOSSLEN:
                            continue
                        G_copy.remove_edge(nod, nei)
                        if nx.has_path(G_copy, nod, nei):
                            for path in my_all_shortest_paths(G_copy, nod, nei):
                                lenPath = len(path)
                                path.sort()
                                SmallestCycles.add(tuple(path))
                                for i in path:
                                    if NodeGirth[i] > lenPath:
                                        NodeGirth[i] = lenPath
                        G_copy.add_edge(nod, nei)

    def StatisticsAndCalculateIndicators(): 
        global NumSmallCycles
        NumSmallCycles = len(SmallestCycles)
        for cyc in SmallestCycles:
            lenCyc = len(cyc)
            CycLenDict[lenCyc] += 1
            for nod in cyc:
                SmallestCyclesOfNodes[nod].add(cyc)
        for objNode,SmaCycs in SmallestCyclesOfNodes.items():
            if len(SmaCycs) == 0:
                continue
            cycleNeighbors = set()
            NeiOccurTimes = {}
            for cyc in SmaCycs:
                for n in cyc:
                    if n in NeiOccurTimes.keys():
                        NeiOccurTimes[n] += 1
                    else:
                        NeiOccurTimes[n] = 1
                cycleNeighbors = cycleNeighbors.union(cyc)
            cycleNeighbors.remove(objNode)
            del NeiOccurTimes[objNode]
            sum = 0
            for nei in cycleNeighbors:
                sum += float(NeiOccurTimes[nei]) / len(SmallestCyclesOfNodes[nei])
            CycleRatio[objNode] = sum + 1
    getSmallestCycles()
    StatisticsAndCalculateIndicators()
    sorted_CycleRatio = dict(sorted(CycleRatio.items(), key=lambda item: (item[0], item[1])))
    return sorted_CycleRatio


def calculate_information_centrality(G):
    NodeNum = G.number_of_nodes()
    sorted_nodes = sorted(G.nodes()) 
    A = nx.to_numpy_array(G, nodelist=sorted_nodes)  
    degrees = np.sum(A, axis=1)  
    D = np.diag(degrees) 
    F = np.ones((NodeNum, NodeNum))  
    R = D - A + F
    try:
        if np.linalg.det(R) != 0:  
            R_inv = np.linalg.inv(R)  
        else:
            raise ValueError("Matrix is singular.")  
    except (ValueError, np.linalg.LinAlgError):  
        print("Warning: Matrix is singular or ill-conditioned. Using pseudo-inverse instead.")
        R_inv = np.linalg.pinv(R, rcond=1e-15) 
    information_centrality = {}
    for i in range(NodeNum):
        harmonic_mean_values = []
        for j in range(NodeNum):
            if j == i:
                continue
            r_ii = R_inv[i, i]
            r_jj = R_inv[j, j]
            r_ij = R_inv[i, j]
            denominator = r_ii + r_jj - 2 * r_ij
            if denominator == 0:
                q_ij = np.nan  
            else:
                q_ij = 1 / denominator
            if not np.isnan(q_ij):
                harmonic_mean_values.append(q_ij)
        if len(harmonic_mean_values) > 0:
            harmonic_mean = len(harmonic_mean_values) / np.sum(1 / np.array(harmonic_mean_values))
        else:
            harmonic_mean = 0  
        information_centrality[i] = harmonic_mean
    sorted_information_centrality = dict(sorted(information_centrality.items(), key=lambda item: (item[0], item[1])))
    return sorted_information_centrality


def calculate_LDD(G):
    G_copy = G.copy()  
    ldd_values = {}  
    step = 1  
    while G_copy.number_of_nodes() > 0:
        degrees = dict(G_copy.degree())  
        min_degree = min(degrees.values())  
        nodes_to_remove = [node for node, degree in degrees.items() if degree == min_degree]
        for node in nodes_to_remove:  
            ldd_values[node] = step
        G_copy.remove_nodes_from(nodes_to_remove) 
        step += 1  
    sorted_ldd_values = dict(sorted(ldd_values.items(), key=lambda item: (item[0], item[1])))
    return sorted_ldd_values


def calculate_MDD(G, lambda_param):
    G_copy = G.copy()
    mdd_values = {}
    k_exhausted = {node: 0 for node in G_copy.nodes()}  
    while G_copy.number_of_nodes() > 0:
        k_residual = dict(G_copy.degree())
        mdd_scores = {
            node: k_residual[node] + lambda_param * k_exhausted[node]
            for node in G_copy.nodes()
        }
        min_mdd = min(mdd_scores.values())
        nodes_to_remove = [node for node, mdd in mdd_scores.items() if mdd == min_mdd]
        for node in nodes_to_remove:
            mdd_values[node] = mdd_scores[node]
        for node in nodes_to_remove:
            neighbors = list(G.neighbors(node))  
            for neighbor in neighbors:
                if neighbor in k_exhausted:
                    k_exhausted[neighbor] += 1
        G_copy.remove_nodes_from(nodes_to_remove)  
    sorted_mdd_values = dict(sorted(mdd_values.items(), key=lambda item: (item[0], item[1])))
    return sorted_mdd_values


def calculate_leverage_centrality(G):
    degrees = dict(G.degree())
    leverage_centrality = {}
    for node in G.nodes():
        degree_i = degrees[node]  
        
        if degree_i == 0:
            leverage_centrality[node] = 0
            continue
        sum_term = 0
        for neighbor in G.neighbors(node):
            degree_j = degrees[neighbor] 
            term = (degree_i - degree_j) / (degree_i + degree_j)
            sum_term += term

        lc_value = (1 / degree_i) * sum_term
        leverage_centrality[node] = lc_value
    sorted_leverage_centrality = dict(sorted(leverage_centrality.items(), key=lambda item: (item[0], item[1])))
    return sorted_leverage_centrality

def calculate_katz_centrality(G, alpha=0.1, beta=1.0, max_iter=1000, tol=1e-6):
    try:
        katz_centrality = nx.katz_centrality(G, alpha=alpha, beta=beta, max_iter=max_iter, tol=tol)
        sorted_katz_centrality = dict(sorted(katz_centrality.items(), key=lambda item: (item[0], item[1])))
        return sorted_katz_centrality
    except nx.PowerIterationFailedConvergence as e:
        print(f"Power iteration failed to converge within {max_iter} iterations: {e}")
        return None

def calculate_Rk(graph, node):
    first_neighbors = set(graph.neighbors(node))
    second_neighbors = set()
    for neighbor in first_neighbors:
        second_neighbors.update(graph.neighbors(neighbor))
    second_neighbors.discard(node)
    return len(first_neighbors) + len(second_neighbors)

def calculate_Qj(graph, node):
    neighbors = set(graph.neighbors(node))
    Qj = sum(calculate_Rk(graph, neighbor) for neighbor in neighbors)
    return Qj

def calculate_LR(graph, node):
    neighbors = set(graph.neighbors(node))
    LRi = sum(calculate_Qj(graph, neighbor) for neighbor in neighbors)
    return LRi

def calculate_kshell_per_component(G):
    components = list(nx.connected_components(G)) 
    k_shell = {}
    for component in components:
        subgraph = G.subgraph(component)
        try:
            kshell = nx.core_number(subgraph)  
            k_shell.update(kshell)
        except nx.NetworkXError as e:
            print(f"Error calculating k-shell for component: {e}")
    sorted_k_shell = dict(sorted(k_shell.items(), key=lambda item: (item[0], item[1])))
    return sorted_k_shell

def calculate_eccentricity_per_component(G):
    components = list(nx.connected_components(G))  
    eccentricity = {}
    for component in components:
        subgraph = G.subgraph(component)
        try:
            ecc = nx.eccentricity(subgraph)  
            ecc_vital = {node: 1 / value for node, value in ecc.items()}  
            eccentricity.update(ecc_vital)
        except nx.NetworkXError as e:
            print(f"Error calculating eccentricity for component: {e}")
    sorted_eccentricity = dict(sorted(eccentricity.items(), key=lambda item: (item[0], item[1])))
    return sorted_eccentricity


def calculate_all_centrality_measures(G, max_iter=1000, tol=1e-6):
    ##################################################
    # Degree Centrality
    ##################################################
    degree_cen = nx.degree_centrality(G)
    degree_centrality = dict(sorted(degree_cen.items(), key=lambda item: (item[0], item[1])))
    
    ##################################################
    # Betweenness Centrality
    ##################################################
    betweenness_cen = nx.betweenness_centrality(G)
    betweenness_centrality = dict(sorted(betweenness_cen.items(), key=lambda item: (item[0], item[1])))
    
    ##################################################
    # Closeness Centrality
    ##################################################
    closeness_cen = nx.closeness_centrality(G)
    closeness_centrality = dict(sorted(closeness_cen.items(), key=lambda item: (item[0], item[1])))
    
    ##################################################
    # Information Centrality
    ##################################################
    information_centrality = calculate_information_centrality(G)
    
    ##################################################
    # Eigenvector Centrality
    ##################################################
    try:
        eigenvector_cen = nx.eigenvector_centrality(G, max_iter=max_iter, tol=tol)
        eigenvector_centrality = dict(sorted(eigenvector_cen.items(), key=lambda item: (item[0], item[1])))
    except nx.PowerIterationFailedConvergence as e:
        print(f"Warning: Eigenvector centrality failed to converge for this graph. Error: {e}")
        eigenvector_centrality = {}
    
    ##################################################
    # Subgraph Centrality
    ##################################################
    sub_cen = nx.subgraph_centrality(G)
    sub_centrality = dict(sorted(sub_cen.items(), key=lambda item: (item[0], item[1])))
    
    ##################################################
    # H-index
    ##################################################
    h_index = calculate_h_index(G)
    
    ##################################################
    # K-shell
    ##################################################
    if not nx.is_connected(G):
        print("The graph is not connected. Calculating k-shell per connected component.")
        k_shell = calculate_kshell_per_component(G)
    else:
        print("The graph is connected. Calculating k-shell for the entire graph.")
        k_sh = nx.core_number(G)
        k_shell = dict(sorted(k_sh.items(), key=lambda item: (item[0], item[1])))
    
    ##################################################
    # Lowest Degree Decomposition(LDD)
    ##################################################
    LDD = calculate_LDD(G)
    
    ##################################################
    # Mixed Degree Decomposition(MDD)
    ##################################################
    MDD = calculate_MDD(G, 0.7)
    
    ##################################################
    # LocalRank
    ##################################################
    local_ranks = {node: calculate_LR(G, node) for node in G.nodes()}
    
    ##################################################
    # Katz Index
    ##################################################
    alpha_values = [0.01, 0.05, 0.1, 0.001, 0.005]  
    beta_value = 1.0  
    for alpha in alpha_values:
        print(f"Trying with alpha={alpha}, beta={beta_value}")
        katz_centrality = calculate_katz_centrality(G, alpha=alpha, beta=beta_value)
        if katz_centrality is not None:
            break
        else:
            print(f"Failed to converge with alpha={alpha}. Trying next value.")
    if katz_centrality is None:
        raise ValueError("Katz centrality calculation failed for all tested alpha values.")
    
    ##################################################
    # Eccentrocity
    ##################################################
    if not nx.is_connected(G):
        print("The graph is not connected. Calculating eccentricity per connected component.")
        eccentricity = calculate_eccentricity_per_component(G)
    else:
        print("The graph is connected. Calculating eccentricity for the entire graph.")
        try:
            ecc = nx.eccentricity(G)
            eccentricity = {node: 1 / value for node, value in ecc.items()}
            eccentricity = dict(sorted(eccentricity.items(), key=lambda item: (item[0], item[1])))
        except nx.NetworkXError as e:
            print(f"Error calculating eccentricity for the entire graph: {e}")
            eccentricity = {}

    ##################################################
    # Cycle Ratio
    ##################################################
    cycle_ratio = calculate_cycle_ratio(G)
    
    ##################################################
    # Collective Influences
    ##################################################
    collective_influence = calculate_collective_influence(G, l=2)
    
    ##################################################
    # Leverage Centrality
    ##################################################
    leverage_centrality= calculate_leverage_centrality(G)

    df_degree = pd.DataFrame.from_dict(degree_centrality, orient='index', columns=['Degree'])
    df_betweenness = pd.DataFrame.from_dict(betweenness_centrality, orient='index', columns=['Betweenness'])
    df_closeness = pd.DataFrame.from_dict(closeness_centrality, orient='index', columns=['Closeness'])
    df_information = pd.DataFrame.from_dict(information_centrality, orient='index', columns=['Information'])
    df_eigenvector = pd.DataFrame.from_dict(eigenvector_centrality, orient='index', columns=['Eigenvector'])
    df_subcentrality = pd.DataFrame.from_dict(sub_centrality, orient='index', columns=['Subcentrality'])
    df_hindex = pd.DataFrame.from_dict(h_index, orient='index', columns=['H-index'])
    df_kshell = pd.DataFrame.from_dict(k_shell, orient='index', columns=['K-shell'])
    df_LDD = pd.DataFrame.from_dict(LDD, orient='index', columns=['LDD'])
    df_MDD = pd.DataFrame.from_dict(MDD, orient='index', columns=['MDD'])
    df_local_rank = pd.DataFrame.from_dict(local_ranks, orient='index', columns=['LocalRank'])
    df_Katz = pd.DataFrame.from_dict(katz_centrality, orient='index', columns=['Katz'])
    df_eccentricity = pd.DataFrame.from_dict(eccentricity, orient='index', columns=['Eccentricity'])
    df_cycle_ratio = pd.DataFrame.from_dict(cycle_ratio, orient='index', columns=['Cycle Ratio'])
    df_collective_influence = pd.DataFrame.from_dict(collective_influence, orient='index', columns=['Collective Influence'])
    df_leverage_centrality = pd.DataFrame.from_dict(leverage_centrality, orient='index', columns=['Leverage Centrality'])
    
    combined_df = pd.concat([df_degree, df_betweenness, df_closeness, df_information, df_eigenvector, df_subcentrality, df_hindex, df_kshell, df_LDD, df_MDD, df_local_rank, df_Katz, df_eccentricity, df_cycle_ratio, df_collective_influence, df_leverage_centrality], axis=1).astype(float)
    
    combined_df.reset_index(inplace=True)
    combined_df.rename(columns={'index': 'Node'}, inplace=True)
    return combined_df