from collections import defaultdict, deque
import math
from typing import Deque, Dict, List, Optional, Set, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from src.benford import BenfordTracker
from src.graph_engine import TwoStageRingDetector

TX_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "hour_sin",
    "hour_cos",
    "sender_account_age_days",
    "receiver_account_age_days",
]

VELOCITY_FEATURES: List[str] = [
    "sender_out_count_10m",
    "sender_out_vol_10m",
    "sender_in_count_10m",
    "sender_in_vol_10m",
    "sender_out_count_1h",
    "sender_out_vol_1h",
    "sender_in_count_1h",
    "sender_in_vol_1h",
    "sender_out_count_24h",
    "sender_out_vol_24h",
    "sender_in_count_24h",
    "sender_in_vol_24h",
    "receiver_in_count_10m",
    "receiver_in_vol_10m",
    "receiver_in_count_1h",
    "receiver_in_vol_1h",
    "receiver_in_count_24h",
    "receiver_in_vol_24h",
    "sender_pass_through_hold_s",
    "sender_time_since_last_inflow_s",
    "sender_net_retention_1h",
]

GRAPH_FEATURES: List[str] = [
    "benford_digit_dev",
    "benford_mad",
    "benford_chi2",
    "sender_in_degree",
    "sender_out_degree",
    "receiver_in_degree",
    "receiver_out_degree",
    "sender_unique_counterparties",
    "receiver_unique_counterparties",
    "sender_pagerank",
    "receiver_pagerank",
    "sender_scc_size",
    "receiver_scc_size",
    "prior_cycle_count_3_5",
    "closes_cycle_3_5",
    "sender_shared_device_accounts",
    "receiver_shared_device_accounts",
]

ALL_FEATURES: List[str] = TX_FEATURES + VELOCITY_FEATURES + GRAPH_FEATURES
FORBIDDEN_COLUMNS: Set[str] = {"is_fraud", "ring_id", "pattern_type", "isFraud", "ground_truth_ring"}


def _prune_window(dq: Deque[Tuple[int, float]], cutoff: int) -> None:
    while dq and dq[0][0] < cutoff:
        dq.popleft()


def _window_stats(dq: Deque[Tuple[int, float]], cutoff: int) -> Tuple[int, float]:
    count = 0
    vol = 0.0
    for ts, amt in dq:
        if ts >= cutoff:
            count += 1
            vol += amt
    return count, vol


def _has_directed_path_bounded(
    adj: Dict[str, Set[str]], start: str, target: str, max_hops: int = 4
) -> int:
    if start not in adj or start == target:
        return 0
    visited = {start}
    queue: Deque[Tuple[str, int]] = deque([(start, 0)])
    while queue:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for nxt in adj.get(node, ()):
            if nxt == target and depth + 1 >= 2:
                return 1
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))
    return 0


def _component_pagerank(sub_g: nx.DiGraph) -> Dict[str, float]:
    n = sub_g.number_of_nodes()
    if n == 0 or sub_g.number_of_edges() == 0:
        return {}
    try:
        return nx.pagerank(sub_g, alpha=0.85, max_iter=200, tol=1e-4)
    except nx.PowerIterationFailedConvergence:
        return {node: 1.0 / n for node in sub_g.nodes()}


def _count_cycles_3_to_5(adj: Dict[str, Set[str]], comp_nodes: List[str]) -> int:
    if len(comp_nodes) < 3:
        return 0
    comp_set = set(comp_nodes)
    count = 0
    for start in comp_nodes:
        stack: List[Tuple[str, List[str]]] = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            if len(path) > 5:
                continue
            for nxt in adj.get(curr, ()):
                if nxt not in comp_set:
                    continue
                if nxt == start and 3 <= len(path) <= 5:
                    count += 1
                elif nxt > start and nxt not in path and len(path) < 5:
                    stack.append((nxt, path + [nxt]))
    return count


class PointInTimeFeatureState:
    def __init__(self) -> None:
        self.created_map: Dict[str, int] = {}
        self.out_history: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self.in_history: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self.last_inflow_ts: Dict[str, int] = {}
        self.hold_times: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=50))
        self.benford = BenfordTracker(min_samples=3)
        self.ring_detector = TwoStageRingDetector()
        self.directed_set_adj: Dict[str, Set[str]] = defaultdict(set)
        self.undirected_neighbors: Dict[str, Set[str]] = defaultdict(set)
        self.in_deg: Dict[str, int] = defaultdict(int)
        self.out_deg: Dict[str, int] = defaultdict(int)
        self.device_accounts: Dict[str, Set[str]] = defaultdict(set)
        self.nx_graph = nx.DiGraph()
        self.comp_members: Dict[str, Set[str]] = {}
        self.comp_stats_cache: Dict[str, Tuple[Dict[str, int], Dict[str, float], int]] = {}

    def get_comp_stats(self, root: str) -> Tuple[Dict[str, int], Dict[str, float], int]:
        cached = self.comp_stats_cache.get(root)
        if cached is not None:
            return cached
        members = list(self.comp_members.get(root, ()))
        if len(members) < 2:
            res: Tuple[Dict[str, int], Dict[str, float], int] = ({}, {}, 0)
            self.comp_stats_cache[root] = res
            return res
        sub_g = self.nx_graph.subgraph(members)
        scc_sizes: Dict[str, int] = {}
        for comp in nx.strongly_connected_components(sub_g):
            c_len = len(comp)
            for node in comp:
                scc_sizes[node] = c_len
        comp_pr = _component_pagerank(sub_g)
        cycles = _count_cycles_3_to_5(self.directed_set_adj, members)
        res = (scc_sizes, comp_pr, cycles)
        self.comp_stats_cache[root] = res
        return res


def build_point_in_time_features(
    transactions_df: pd.DataFrame,
    accounts_df: Optional[pd.DataFrame] = None,
    state: Optional[PointInTimeFeatureState] = None,
) -> pd.DataFrame:
    df = transactions_df.sort_values(by=["timestamp", "tx_id"]).reset_index(drop=True)
    if state is None:
        state = PointInTimeFeatureState()
    if accounts_df is not None and len(accounts_df) > 0:
        state.created_map.update(
            zip(accounts_df["account_id"].astype(str), accounts_df["created_at"].astype(int))
        )

    created_map = state.created_map
    out_history = state.out_history
    in_history = state.in_history
    last_inflow_ts = state.last_inflow_ts
    hold_times = state.hold_times
    benford = state.benford
    ring_detector = state.ring_detector
    directed_set_adj = state.directed_set_adj
    undirected_neighbors = state.undirected_neighbors
    in_deg = state.in_deg
    out_deg = state.out_deg
    device_accounts = state.device_accounts
    nx_graph = state.nx_graph
    comp_members = state.comp_members
    comp_stats_cache = state.comp_stats_cache

    feature_rows: List[Dict[str, float]] = [{} for _ in range(len(df))]

    timestamps = df["timestamp"].to_numpy()
    senders = df["sender_id"].astype(str).tolist()
    receivers = df["receiver_id"].astype(str).tolist()
    amounts = df["amount"].astype(float).tolist()
    s_devs = df["sender_device_id"].astype(str).tolist()
    r_devs = df["receiver_device_id"].astype(str).tolist()
    n = len(df)
    idx = 0

    while idx < n:
        curr_ts = int(timestamps[idx])
        batch_end = idx + 1
        while batch_end < n and int(timestamps[batch_end]) == curr_ts:
            batch_end += 1

        hour = (curr_ts % 86400) / 3600.0
        hour_rad = 2.0 * math.pi * (hour / 24.0)
        hour_sin = math.sin(hour_rad)
        hour_cos = math.cos(hour_rad)

        for row_idx in range(idx, batch_end):
            sender = senders[row_idx]
            receiver = receivers[row_idx]
            amount = amounts[row_idx]
            s_dev = s_devs[row_idx]
            r_dev = r_devs[row_idx]

            _prune_window(out_history[sender], curr_ts - 86400)
            _prune_window(in_history[sender], curr_ts - 86400)
            _prune_window(in_history[receiver], curr_ts - 86400)

            s_out_c10, s_out_v10 = _window_stats(out_history[sender], curr_ts - 600)
            s_in_c10, s_in_v10 = _window_stats(in_history[sender], curr_ts - 600)
            s_out_c1h, s_out_v1h = _window_stats(out_history[sender], curr_ts - 3600)
            s_in_c1h, s_in_v1h = _window_stats(in_history[sender], curr_ts - 3600)
            s_out_c24, s_out_v24 = _window_stats(out_history[sender], curr_ts - 86400)
            s_in_c24, s_in_v24 = _window_stats(in_history[sender], curr_ts - 86400)

            r_in_c10, r_in_v10 = _window_stats(in_history[receiver], curr_ts - 600)
            r_in_c1h, r_in_v1h = _window_stats(in_history[receiver], curr_ts - 3600)
            r_in_c24, r_in_v24 = _window_stats(in_history[receiver], curr_ts - 86400)

            s_holds = hold_times.get(sender)
            median_hold = float(np.median(s_holds)) if s_holds else 86400.0
            if sender in last_inflow_ts:
                time_since_in = float(min(86400, max(0, curr_ts - last_inflow_ts[sender])))
            else:
                time_since_in = 86400.0
            net_ret_1h = (s_in_v1h - s_out_v1h) / (s_in_v1h + s_out_v1h + 1e-6)

            s_root = ring_detector.dsu.find(sender) if sender in ring_detector.nodes else None
            r_root = ring_detector.dsu.find(receiver) if receiver in ring_detector.nodes else None

            if s_root is not None:
                bf = benford.score_aggregate(comp_members[s_root], amount)
            else:
                bf = benford.score(sender, amount)

            if s_root is not None:
                s_scc_map, s_pr_map, prior_cycles = state.get_comp_stats(s_root)
                sender_scc = s_scc_map.get(sender, 1)
                sender_pr = float(s_pr_map.get(sender, 0.0))
                if r_root == s_root:
                    receiver_scc = s_scc_map.get(receiver, 1)
                    receiver_pr = float(s_pr_map.get(receiver, 0.0))
                elif r_root is not None:
                    r_scc_map, r_pr_map, _ = state.get_comp_stats(r_root)
                    receiver_scc = r_scc_map.get(receiver, 1)
                    receiver_pr = float(r_pr_map.get(receiver, 0.0))
                else:
                    receiver_scc = 1
                    receiver_pr = 0.0
            else:
                sender_scc = 1
                sender_pr = 0.0
                prior_cycles = 0
                if r_root is not None:
                    r_scc_map, r_pr_map, _ = state.get_comp_stats(r_root)
                    receiver_scc = r_scc_map.get(receiver, 1)
                    receiver_pr = float(r_pr_map.get(receiver, 0.0))
                else:
                    receiver_scc = 1
                    receiver_pr = 0.0

            closes_cycle = _has_directed_path_bounded(directed_set_adj, receiver, sender, max_hops=4)

            s_age = max(0.0, (curr_ts - created_map.get(sender, curr_ts)) / 86400.0)
            r_age = max(0.0, (curr_ts - created_map.get(receiver, curr_ts)) / 86400.0)

            feature_rows[row_idx] = {
                "amount": amount,
                "log_amount": math.log1p(max(0.0, amount)),
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "sender_account_age_days": s_age,
                "receiver_account_age_days": r_age,
                "sender_out_count_10m": float(s_out_c10),
                "sender_out_vol_10m": float(s_out_v10),
                "sender_in_count_10m": float(s_in_c10),
                "sender_in_vol_10m": float(s_in_v10),
                "sender_out_count_1h": float(s_out_c1h),
                "sender_out_vol_1h": float(s_out_v1h),
                "sender_in_count_1h": float(s_in_c1h),
                "sender_in_vol_1h": float(s_in_v1h),
                "sender_out_count_24h": float(s_out_c24),
                "sender_out_vol_24h": float(s_out_v24),
                "sender_in_count_24h": float(s_in_c24),
                "sender_in_vol_24h": float(s_in_v24),
                "receiver_in_count_10m": float(r_in_c10),
                "receiver_in_vol_10m": float(r_in_v10),
                "receiver_in_count_1h": float(r_in_c1h),
                "receiver_in_vol_1h": float(r_in_v1h),
                "receiver_in_count_24h": float(r_in_c24),
                "receiver_in_vol_24h": float(r_in_v24),
                "sender_pass_through_hold_s": median_hold,
                "sender_time_since_last_inflow_s": time_since_in,
                "sender_net_retention_1h": float(net_ret_1h),
                "benford_digit_dev": bf["benford_digit_dev"],
                "benford_mad": bf["benford_mad"],
                "benford_chi2": bf["benford_chi2"],
                "sender_in_degree": float(in_deg[sender]),
                "sender_out_degree": float(out_deg[sender]),
                "receiver_in_degree": float(in_deg[receiver]),
                "receiver_out_degree": float(out_deg[receiver]),
                "sender_unique_counterparties": float(len(undirected_neighbors[sender])),
                "receiver_unique_counterparties": float(len(undirected_neighbors[receiver])),
                "sender_pagerank": sender_pr,
                "receiver_pagerank": receiver_pr,
                "sender_scc_size": float(sender_scc),
                "receiver_scc_size": float(receiver_scc),
                "prior_cycle_count_3_5": float(prior_cycles),
                "closes_cycle_3_5": float(closes_cycle),
                "sender_shared_device_accounts": float(len(device_accounts[s_dev])),
                "receiver_shared_device_accounts": float(len(device_accounts[r_dev])),
            }

        for row_idx in range(idx, batch_end):
            sender = senders[row_idx]
            receiver = receivers[row_idx]
            amount = amounts[row_idx]
            s_dev = s_devs[row_idx]
            r_dev = r_devs[row_idx]

            if sender in last_inflow_ts:
                hold_s = float(max(0, curr_ts - last_inflow_ts[sender]))
                if hold_s <= 86400.0:
                    hold_times[sender].append(hold_s)

            out_history[sender].append((curr_ts, amount))
            in_history[receiver].append((curr_ts, amount))
            last_inflow_ts[receiver] = curr_ts

            benford.update(sender, amount)
            if sender not in ring_detector.nodes:
                comp_members[sender] = {sender}
            if receiver not in ring_detector.nodes:
                comp_members[receiver] = {receiver}
            r1 = ring_detector.dsu.find(sender)
            r2 = ring_detector.dsu.find(receiver)
            ring_detector.add_edge(sender, receiver)
            new_root = ring_detector.dsu.find(sender)
            if r1 != r2:
                merged = comp_members.pop(r1, {sender}) | comp_members.pop(r2, {receiver})
                comp_members[new_root] = merged
                comp_stats_cache.pop(r1, None)
                comp_stats_cache.pop(r2, None)
            elif new_root != r1:
                comp_members[new_root] = comp_members.pop(r1, {sender})
                comp_stats_cache.pop(r1, None)

            if receiver not in directed_set_adj[sender]:
                directed_set_adj[sender].add(receiver)
                out_deg[sender] += 1
                in_deg[receiver] += 1
                nx_graph.add_edge(sender, receiver)
                comp_stats_cache.pop(new_root, None)

            undirected_neighbors[sender].add(receiver)
            undirected_neighbors[receiver].add(sender)
            device_accounts[s_dev].add(sender)
            device_accounts[r_dev].add(receiver)

        idx = batch_end

    feat_df = pd.DataFrame(feature_rows, columns=ALL_FEATURES)
    assert not any(col in feat_df.columns for col in FORBIDDEN_COLUMNS)
    return feat_df
