"""
Normalizer for the static + dynamic C++ feature dataset.

Five buckets, each with its own transformer applied via ColumnTransformer:

  A. Bounded ratios [0,1]                  -> passthrough
  B. Binary flags                          -> passthrough (cast to int)
  C. Small bounded counts                  -> MinMaxScaler
  D. Heavy-tailed counts                   -> 99% clip + log1p + StandardScaler
  E. Timing/memory with messy tails        -> 99% clip + log1p + RobustScaler

Pre-processing applied before the ColumnTransformer:
  - Drop identifier (`file`), control flag (`S_uses_stdin`), and the
    never-computed `D6_memory_usage_avg`.
  - Fill NaN in all dynamic features with 0 (compile/runtime failures
    mean nothing was measured, not that something is missing).
  - Cast booleans (`D11_compilation_success`, `D8_memory_leak_detected`)
    to int.
  - Pre-scale `D4_cpu_utilization_percent`: clip to [0, 200] then /100.

Usage:
    norm = Normalizer()
    X_train = norm.fit_transform(df_train)
    X_test  = norm.transform(df_test)
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)


DROP_COLS = ["file", "D6_memory_usage_avg", "S_uses_stdin"]

BUCKET_A_RATIOS = [
    "S3_comment_ratio",
    "S11_code_duplication",
    "S19_encapsulation_score",
    "S20_cohesion_score",
    "D4_cpu_utilization_percent",
]

BUCKET_B_BINARY = [
    "D8_memory_leak_detected",
    "D11_compilation_success",
]

BUCKET_C_MINMAX = [
    "S4_cyclomatic_comp_avg",
    "S8_max_nesting_depth",
    "S9_num_avg_parameters",
    "S12_variable_name_length_avg",
    "S15_imports_count",
]

BUCKET_D_LOG_STD = [
    "S2_code_lines",
    "S5_cyclomatic_comp_max",
    "S6_num_functions",
    "S7_avg_function_length",
    "S10_global_variables",
    "S13_magic_number_count",
    "S14_error_handling_count",
    "S16_num_classes",
    "S17_avg_method_per_class",
    "S18_inheritance_usage",
    "D7_memory_allocation_count",
    "D9_function_call_max_depth",
    "D10_function_calls_total",
    "D12_runtime_error_count",
]

BUCKET_E_LOG_ROB = [
    "D1_execution_time_total",
    "D2_cpu_time_user",
    "D3_cpu_time_system",
    "D5_memory_usage_peak",
]

ALL_FEATURES = (
    BUCKET_A_RATIOS
    + BUCKET_B_BINARY
    + BUCKET_C_MINMAX
    + BUCKET_D_LOG_STD
    + BUCKET_E_LOG_ROB
)

DYNAMIC_FEATURES = [c for c in ALL_FEATURES if c.startswith("D")]


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Winsorize each column at the given upper percentile, learned at fit time."""

    def __init__(self, percentile=99):
        self.percentile = percentile

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.upper_ = np.nanpercentile(X, self.percentile, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.minimum(X, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


class Normalizer:
    def __init__(self, clip_percentile=99):
        log_clip_std = Pipeline([
            ("clip", PercentileClipper(clip_percentile)),
            ("log", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
            ("std", StandardScaler()),
        ])
        log_clip_rob = Pipeline([
            ("clip", PercentileClipper(clip_percentile)),
            ("log", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
            ("rob", RobustScaler()),
        ])

        self.transformer = ColumnTransformer(
            transformers=[
                ("ratios", "passthrough",  BUCKET_A_RATIOS),
                ("binary", "passthrough",  BUCKET_B_BINARY),
                ("minmax", MinMaxScaler(), BUCKET_C_MINMAX),
                ("logstd", log_clip_std,   BUCKET_D_LOG_STD),
                ("logrob", log_clip_rob,   BUCKET_E_LOG_ROB),
            ],
            remainder="drop",
        )
        self._fitted = False

    def _preprocess(self, df):
        df = df.copy()

        for c in DROP_COLS:
            if c in df.columns:
                df = df.drop(columns=c)

        bool_map = {"True": 1, "False": 0, True: 1, False: 0}
        for c in ("D11_compilation_success", "D8_memory_leak_detected"):
            if c in df.columns:
                df[c] = df[c].replace(bool_map).fillna(0).astype(int)

        for c in DYNAMIC_FEATURES:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        if "D4_cpu_utilization_percent" in df.columns:
            df["D4_cpu_utilization_percent"] = (
                df["D4_cpu_utilization_percent"].clip(lower=0, upper=200) / 100.0
            )

        return df

    def _validate_columns(self, df):
        missing = [c for c in ALL_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Input dataframe missing columns: {missing}")

    def fit(self, df):
        df = self._preprocess(df)
        self._validate_columns(df)
        self.transformer.fit(df)
        self._fitted = True
        return self

    def transform(self, df):
        if not self._fitted:
            raise RuntimeError("Normalizer is not fitted. Call fit() first.")
        original_index = df.index
        df = self._preprocess(df)
        self._validate_columns(df)
        X = self.transformer.transform(df)
        return pd.DataFrame(X, columns=self.feature_names(), index=original_index)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def feature_names(self):
        names = self.transformer.get_feature_names_out()
        return [n.split("__", 1)[-1] for n in names]


if __name__ == "__main__":
    import sys

    src = sys.argv[1] if len(sys.argv) > 1 else "features.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "features_normalized.csv"

    df = pd.read_csv(src)
    norm = Normalizer()
    out = norm.fit_transform(df)

    if "file" in df.columns:
        out.insert(0, "file", df["file"].values)

    out.to_csv(dst, index=False)
    print(f"Normalized {len(df)} rows x {len(norm.feature_names())} features -> {dst}")
