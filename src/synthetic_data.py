import pandas as pd
import numpy as np
from typing import Optional

def generate_synthetic_ground_truth(
    base_step: int = 1, 
    num_rings: int = 10, 
    num_fanouts: int = 15,
    random_seed: Optional[int] = 42
) -> pd.DataFrame:
    """
    Generates synthetic transaction logs containing:
    1. Circular laundering rings (isFraud=1, ground_truth_ring=1)
    2. Fan-out / diamond DAGs (isFraud=0, ground_truth_ring=0)
    """
    if random_seed is not None:
        np.random.seed(random_seed)
        
    records = []
    
    # 1. Multi-hop circular wash rings with 3% decay per hop
    for ring_id in range(num_rings):
        ring_size = int(np.random.randint(3, 6))
        nodes = [f"RING_{ring_id}_NODE_{i}" for i in range(ring_size)]
        init_amount = float(np.random.uniform(30000, 90000))
        curr_step = base_step + int(np.random.randint(1, 20))
        
        for i in range(ring_size):
            src = nodes[i]
            dst = nodes[(i + 1) % ring_size]
            # Smurfing/fee deduction simulation
            amount = round(init_amount * (0.97 ** i), 2)
            records.append({
                "step": curr_step + i,
                "type": "TRANSFER",
                "amount": amount,
                "nameOrig": src,
                "nameDest": dst,
                "isFraud": 1,
                "pattern_type": "CIRCULAR_RING",
                "ground_truth_ring": 1
            })

    # 2. Legitimate Split/Fan-Out DAGs (A -> B, A -> C, B -> C)
    for fo_id in range(num_fanouts):
        curr_step = base_step + int(np.random.randint(1, 20))
        a = f"FANOUT_{fo_id}_A"
        b = f"FANOUT_{fo_id}_B"
        c = f"FANOUT_{fo_id}_C"
        base_amt = float(np.random.uniform(5000, 25000))
        
        # A -> B
        records.append({
            "step": curr_step, "type": "TRANSFER", "amount": base_amt,
            "nameOrig": a, "nameDest": b, "isFraud": 0,
            "pattern_type": "FANOUT_DAG", "ground_truth_ring": 0
        })
        # A -> C
        records.append({
            "step": curr_step + 1, "type": "TRANSFER", "amount": round(base_amt * 0.5, 2),
            "nameOrig": a, "nameDest": c, "isFraud": 0,
            "pattern_type": "FANOUT_DAG", "ground_truth_ring": 0
        })
        # B -> C
        records.append({
            "step": curr_step + 2, "type": "TRANSFER", "amount": round(base_amt * 0.48, 2),
            "nameOrig": b, "nameDest": c, "isFraud": 0,
            "pattern_type": "FANOUT_DAG", "ground_truth_ring": 0
        })

    df = pd.DataFrame(records)
    return df.sort_values(by=["step"]).reset_index(drop=True)