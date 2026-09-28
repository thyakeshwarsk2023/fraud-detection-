from collections import defaultdict
from typing import Dict, List, Set, Tuple

class UnionFind:
    """Stage A: Undirected Disjoint Set Union with path compression and rank."""
    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            return item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])  # Path compression
        return self.parent[item]

    def union(self, item1: str, item2: str):
        root1 = self.find(item1)
        root2 = self.find(item2)
        if root1 != root2:
            if self.rank[root1] > self.rank[root2]:
                self.parent[root2] = root1
            elif self.rank[root1] < self.rank[root2]:
                self.parent[root1] = root2
            else:
                self.parent[root2] = root1
                self.rank[root1] += 1

class TwoStageRingDetector:
    """
    Two-Stage topological detector:
    Stage A (Union-Find): Discovers weakly connected candidate clusters >= 3 nodes.
    Stage B (3-Color DFS): Validates directed back-edges to isolate true circular rings.
    """
    def __init__(self):
        self.dsu = UnionFind()
        self.directed_adj: Dict[str, List[str]] = defaultdict(list)
        self.nodes: Set[str] = set()

    def add_edge(self, u: str, v: str):
        self.nodes.add(u)
        self.nodes.add(v)
        self.directed_adj[u].append(v)
        self.dsu.union(u, v)

    def get_components(self) -> Dict[str, List[str]]:
        components = defaultdict(list)
        for node in self.nodes:
            root = self.dsu.find(node)
            components[root].append(node)
        return components

    def find_directed_cycles_in_component(self, comp_nodes: List[str]) -> Tuple[bool, List[List[str]]]:
        """Stage B: Three-color DFS (WHITE=0, GRAY=1, BLACK=2) strictly within a candidate component."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {u: WHITE for u in comp_nodes}
        path = []
        cycles = []
        comp_set = set(comp_nodes)

        def dfs(u: str):
            color[u] = GRAY
            path.append(u)
            
            for v in self.directed_adj[u]:
                if v not in comp_set:
                    continue
                if color[v] == GRAY:
                    # Detected back-edge: extract the active cycle path
                    cycle_start_idx = path.index(v)
                    cycles.append(list(path[cycle_start_idx:]) + [v])
                elif color[v] == WHITE:
                    dfs(v)
                    
            path.pop()
            color[u] = BLACK

        for node in comp_nodes:
            if color[node] == WHITE:
                dfs(node)

        return (len(cycles) > 0), cycles

    def run_detection(self) -> Tuple[Dict[str, bool], Dict[str, bool], List[List[str]]]:
        candidate_flags = {node: False for node in self.nodes}
        confirmed_flags = {node: False for node in self.nodes}
        all_detected_cycles = []

        components = self.get_components()
        for _, members in components.items():
            # A ring requires at least 3 distinct parties
            if len(members) >= 3:
                for node in members:
                    candidate_flags[node] = True
                
                has_cycle, cycles = self.find_directed_cycles_in_component(members)
                if has_cycle:
                    all_detected_cycles.extend(cycles)
                    for cycle in cycles:
                        for node in cycle:
                            confirmed_flags[node] = True

        return candidate_flags, confirmed_flags, all_detected_cycles

if __name__ == "__main__":
    from src.synthetic_data import generate_synthetic_ground_truth

    print("Running Stage A & B topological verification test...")
    df_test = generate_synthetic_ground_truth(num_rings=1, num_fanouts=1, random_seed=42)

    detector = TwoStageRingDetector()
    for _, row in df_test.iterrows():
        detector.add_edge(row["nameOrig"], row["nameDest"])

    candidates, confirmed, detected_cycles = detector.run_detection()

    fanout_node = "FANOUT_0_A"
    ring_node = "RING_0_NODE_0"

    print(f"[{fanout_node}] Candidate: {candidates.get(fanout_node)} | Confirmed Ring: {confirmed.get(fanout_node)}")
    print(f"[{ring_node}] Candidate: {candidates.get(ring_node)} | Confirmed Ring: {confirmed.get(ring_node)}")
    print(f"Total Confirmed Cycles: {len(detected_cycles)}")

    # Verification assertions
    assert candidates.get(fanout_node) is True, "Fan-out should pass Stage A (Candidate)"
    assert confirmed.get(fanout_node) is False, "Fan-out DAG must NOT pass Stage B (Not a circular cycle)"
    assert candidates.get(ring_node) is True, "Ring node must pass Stage A (Candidate)"
    assert confirmed.get(ring_node) is True, "Ring node must pass Stage B (Confirmed)"
    assert len(detected_cycles) == 1, "Exactly one circular ring should be detected"
    print("SUCCESS: Day 1 Topological Engine Passed all assertions.")