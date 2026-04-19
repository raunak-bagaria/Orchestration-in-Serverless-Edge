import pandas as pd
import glob

# 1. Look at the CallGraph (This gives us our Graph Edges)
# Schema: timestamp, traceid, rpcid, upstream_ms, downstream_ms, rpc_type...
cg_files = glob.glob("data/CallGraph/*.csv")
if cg_files:
    df_cg = pd.read_csv(cg_files[0], header=None, on_bad_lines='skip', low_memory=False)
    print("\n--- CallGraph (First 5 rows) ---")
    print(df_cg.head())

# 2. Look at MSMetrics (This gives us our Node Features like CPU/Memory)
# Schema: timestamp, ms_id, cpu_usage, mem_usage, instances...
ms_files = glob.glob("data/MSMetrics/*.csv")
if ms_files:
    df_ms = pd.read_csv(ms_files[0], header=None, on_bad_lines='skip', low_memory=False)
    print("\n--- MSMetrics (First 5 rows) ---")
    print(df_ms.head())

# 3. Look at MSRTMCR (This gives us Edge Features like Latency/Call Rates)
# Schema: timestamp, upstream_ms, downstream_ms, avg_rt, call_count...
rt_files = glob.glob("data/MSRTMCR/*.csv")
if rt_files:
    df_rt = pd.read_csv(rt_files[0], header=None, on_bad_lines='skip', low_memory=False)
    print("\n--- MSRTMCR (First 5 rows) ---")
    print(df_rt.head())
