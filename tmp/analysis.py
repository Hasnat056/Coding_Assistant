import pandas as pd
import numpy as np

df = pd.read_csv("plots/features.csv")

bucket = [
    "S2_code_lines",
    "S4_cyclomatic_comp_avg",
    "S5_cyclomatic_comp_max",
    "S6_num_functions",
    "S7_avg_function_length",
    "S10_global_variables",
    "S13_magic_number_count",
    "S14_error_handling_count",
    "S15_imports_count",
    "S16_num_classes",
    "S17_avg_method_per_class",
    "S18_inheritance_usage",
    "D7_memory_allocation_count",
    "D9_function_call_max_depth",
    "D10_function_calls_total",
    "D12_runtime_error_count"
]
for i in range(len(bucket)):
    col = df[bucket[i]]

    print(col.describe())
    print(f"\nSkewness: {col.skew():.4f}")
    print(f"99th percentile: {col.quantile(0.99):.4f}")

    print()
    col_clipped_99 = col[col <= col.quantile(0.99)]
    print(f"Skewness after clip at 0.99: {col_clipped_99.skew():.4f}")
    col_log_99 = np.log1p(col_clipped_99)
    print(f"Skewness after clip at 0.99 + log1p: {col_log_99.skew():.4f}")
    print(col_log_99.describe())

    print()
    col_clipped_999 = col[col <= col.quantile(0.999)]
    print(f"Skewness after clip at 0.999: {col_clipped_999.skew():.4f}")
    col_log_999 = np.log1p(col_clipped_999)
    print(f"Skewness after clip at 0.999 + log1p: {col_log_999.skew():.4f}")
    print(col_log_999.describe())
    print()
    print("=======================================================================")