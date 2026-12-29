import pandas as pd
import numpy as np
from typing import Optional, Tuple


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


def generate_fraudgraph_dataset(
    num_background: int = 7500,
    num_rings: int = 55,
    num_smurf_chains: int = 45,
    num_fanouts: int = 120,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_seed)
    start_ts = 1735689600
    horizon_seconds = 14 * 86400

    records = []
    account_created = {}
    account_device = {}

    num_communities = 350
    community_accounts = []
    community_windows = []
    for c_idx in range(num_communities):
        size = int(rng.integers(4, 10))
        members = [f"USER_{c_idx}_{m}" for m in range(size)]
        community_accounts.append(members)
        comm_span = int(rng.integers(86400, 3 * 86400))
        comm_start = int(start_ts + rng.integers(0, horizon_seconds - comm_span))
        community_windows.append((comm_start, comm_start + comm_span))
        for acc in members:
            if rng.random() < 0.30:
                age_days = float(rng.uniform(3, 90))
            else:
                age_days = float(rng.uniform(30, 730))
            account_created[acc] = int(comm_start - age_days * 86400)
            account_device[acc] = f"DEV_{acc}"

    for _ in range(num_background):
        c_idx = int(rng.integers(0, num_communities))
        comm = community_accounts[c_idx]
        w_start, w_end = community_windows[c_idx]
        src, dst = rng.choice(comm, size=2, replace=False)
        ts = int(rng.integers(w_start, w_end))
        if rng.random() < 0.30:
            amt = float(rng.uniform(12000.0, 65000.0))
        else:
            amt = float(np.clip(np.exp(rng.normal(7.9, 1.35)), 100.0, 95000.0))
        records.append({
            "timestamp": ts,
            "sender_id": str(src),
            "receiver_id": str(dst),
            "amount": round(amt, 2),
            "sender_device_id": account_device[str(src)],
            "receiver_device_id": account_device[str(dst)],
            "is_fraud": 0,
            "ring_id": None,
            "pattern_type": "NORMAL_P2P",
        })

    for fo_id in range(num_fanouts):
        base_ts = int(start_ts + rng.integers(3600, horizon_seconds - 7200))
        a = f"FANOUT_{fo_id}_A"
        b = f"FANOUT_{fo_id}_B"
        c = f"FANOUT_{fo_id}_C"
        d = f"FANOUT_{fo_id}_D"
        for acc in (a, b, c, d):
            age_days = float(rng.uniform(45, 500))
            account_created[acc] = int(base_ts - age_days * 86400)
            account_device[acc] = f"DEV_{acc}"

        base_amt = float(np.clip(np.exp(rng.normal(9.4, 0.75)), 5000.0, 65000.0))
        splits = [
            (a, b, base_amt, 0),
            (a, c, round(base_amt * 0.5, 2), int(rng.integers(120, 1800))),
            (b, c, round(base_amt * 0.48, 2), int(rng.integers(1800, 5400))),
            (a, d, round(base_amt * 0.35, 2), int(rng.integers(600, 3600))),
        ]
        for src, dst, amt, offset in splits:
            records.append({
                "timestamp": base_ts + offset,
                "sender_id": src,
                "receiver_id": dst,
                "amount": amt,
                "sender_device_id": account_device[src],
                "receiver_device_id": account_device[dst],
                "is_fraud": 0,
                "ring_id": None,
                "pattern_type": "FANOUT_DAG",
            })

    for r_id in range(num_rings):
        ring_size = int(rng.integers(3, 6))
        nodes = [f"RING_{r_id}_NODE_{i}" for i in range(ring_size)]
        c_idx = int(rng.integers(0, num_communities))
        w_start, w_end = community_windows[c_idx]
        base_ts = int(rng.integers(w_start + 600, max(w_start + 1200, w_end - 3600)))
        shared_dev = f"DEV_RING_{r_id}_SHARED"
        for idx, acc in enumerate(nodes):
            if rng.random() < 0.50:
                age_days = float(rng.uniform(2, 90))
            else:
                age_days = float(rng.uniform(90, 360))
            account_created[acc] = int(base_ts - age_days * 86400)
            account_device[acc] = shared_dev if idx < max(2, ring_size - 1) else f"DEV_{acc}"

        if rng.random() < 0.45:
            init_amt = float(rng.uniform(47000.0, 49900.0))
        else:
            init_amt = float(rng.uniform(4000.0, 45000.0))

        victim, cashout = rng.choice(community_accounts[c_idx], size=2, replace=False)
        records.append({
            "timestamp": base_ts - int(rng.integers(30, 300)),
            "sender_id": str(victim),
            "receiver_id": nodes[0],
            "amount": round(init_amt * 1.02, 2),
            "sender_device_id": account_device[str(victim)],
            "receiver_device_id": account_device[nodes[0]],
            "is_fraud": 0,
            "ring_id": None,
            "pattern_type": "NORMAL_P2P",
        })

        curr_ts = base_ts
        ring_name = f"RING_{r_id}"
        amt = init_amt
        for idx in range(ring_size):
            src = nodes[idx]
            dst = nodes[(idx + 1) % ring_size]
            amt = round(init_amt * (0.97 ** idx), 2)
            records.append({
                "timestamp": curr_ts,
                "sender_id": src,
                "receiver_id": dst,
                "amount": amt,
                "sender_device_id": account_device[src],
                "receiver_device_id": account_device[dst],
                "is_fraud": 1,
                "ring_id": ring_name,
                "pattern_type": "CIRCULAR_RING",
            })
            curr_ts += int(rng.integers(20, 240))

        records.append({
            "timestamp": curr_ts + int(rng.integers(60, 400)),
            "sender_id": nodes[0],
            "receiver_id": str(cashout),
            "amount": round(amt * 0.96, 2),
            "sender_device_id": account_device[nodes[0]],
            "receiver_device_id": account_device[str(cashout)],
            "is_fraud": 0,
            "ring_id": None,
            "pattern_type": "NORMAL_P2P",
        })

    for s_id in range(num_smurf_chains):
        chain_len = int(rng.integers(3, 6))
        nodes = [f"SMURF_{s_id}_NODE_{i}" for i in range(chain_len + 1)]
        c_idx = int(rng.integers(0, num_communities))
        w_start, w_end = community_windows[c_idx]
        base_ts = int(rng.integers(w_start + 600, max(w_start + 1200, w_end - 3600)))
        shared_dev = f"DEV_SMURF_{s_id}_SHARED"
        for idx, acc in enumerate(nodes):
            if rng.random() < 0.50:
                age_days = float(rng.uniform(1, 80))
            else:
                age_days = float(rng.uniform(80, 320))
            account_created[acc] = int(base_ts - age_days * 86400)
            account_device[acc] = shared_dev if 1 <= idx <= chain_len - 1 else f"DEV_{acc}"

        if rng.random() < 0.45:
            init_amt = float(rng.uniform(47000.0, 49900.0))
        else:
            init_amt = float(rng.uniform(4500.0, 44000.0))

        victim, cashout = rng.choice(community_accounts[c_idx], size=2, replace=False)
        records.append({
            "timestamp": base_ts - int(rng.integers(30, 300)),
            "sender_id": str(victim),
            "receiver_id": nodes[0],
            "amount": round(init_amt * 1.02, 2),
            "sender_device_id": account_device[str(victim)],
            "receiver_device_id": account_device[nodes[0]],
            "is_fraud": 0,
            "ring_id": None,
            "pattern_type": "NORMAL_P2P",
        })

        curr_ts = base_ts
        ring_name = f"SMURF_{s_id}"
        amt = init_amt
        for idx in range(chain_len):
            src = nodes[idx]
            dst = nodes[idx + 1]
            amt = round(init_amt * (0.98 ** idx), 2)
            records.append({
                "timestamp": curr_ts,
                "sender_id": src,
                "receiver_id": dst,
                "amount": amt,
                "sender_device_id": account_device[src],
                "receiver_device_id": account_device[dst],
                "is_fraud": 1,
                "ring_id": ring_name,
                "pattern_type": "SMURF_CHAIN",
            })
            curr_ts += int(rng.integers(15, 180))

        records.append({
            "timestamp": curr_ts + int(rng.integers(60, 400)),
            "sender_id": nodes[-1],
            "receiver_id": str(cashout),
            "amount": round(amt * 0.96, 2),
            "sender_device_id": account_device[nodes[-1]],
            "receiver_device_id": account_device[str(cashout)],
            "is_fraud": 0,
            "ring_id": None,
            "pattern_type": "NORMAL_P2P",
        })

    tx_df = pd.DataFrame(records)
    tx_df = tx_df.sort_values(by=["timestamp", "sender_id", "receiver_id"]).reset_index(drop=True)
    tx_df["tx_id"] = [f"TX_{i:06d}" for i in range(len(tx_df))]
    cols = [
        "tx_id",
        "timestamp",
        "sender_id",
        "receiver_id",
        "amount",
        "sender_device_id",
        "receiver_device_id",
        "is_fraud",
        "ring_id",
        "pattern_type",
    ]
    tx_df = tx_df[cols]

    accounts_df = pd.DataFrame(
        [{"account_id": acc_id, "created_at": created_at} for acc_id, created_at in sorted(account_created.items())]
    )
    return tx_df, accounts_df
