import pandas as pd
import numpy as np

df = pd.read_csv("plots/features.csv")

problematic = [
    "S10_global_variables",
    "S14_error_handling_count",
    "S16_num_classes",
    "S17_avg_method_per_class",
    "S18_inheritance_usage",
    "D7_memory_allocation_count",
    "D9_function_call_max_depth",
    "D10_function_calls_total",
    "D12_runtime_error_count"
]

thresholds = [0, 0.01, 0.1, 0.5, 1.0, 0.001, 0.0001]

for col_name in problematic:
    col = df[col_name]
    print(f"\n{col_name}:")
    for t in thresholds:
        pct = (col <= t).sum() / len(col) * 100
        print(f"  <= {t}: {pct:.1f}%")