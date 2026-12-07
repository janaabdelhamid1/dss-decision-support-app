import numpy as np
import pandas as pd


def normalize_weights(weights):
    total = sum(weights.values())
    return {col: w / total for col, w in weights.items()}


def run_decision_matrix(df, weights, criteria_types):
    w = normalize_weights(weights)
    norm_df = pd.DataFrame(index=df.index)

    # Step 1: Normalize values (0 to 1)
    for col in df.columns:
        if criteria_types[col] == "benefit":
            norm_df[col] = df[col] / df[col].max()
        else:  # cost
            norm_df[col] = df[col].min() / df[col]

    # Step 2: Multiply by criteria weights
    weighted_df = pd.DataFrame(index=df.index)
    for col in df.columns:
        weighted_df[col] = norm_df[col] * w[col]

    # Step 3: Calculate total score and rank
    result = pd.DataFrame(index=df.index)
    result["Score"] = weighted_df.sum(axis=1).round(4)
    result["Rank"] = result["Score"].rank(ascending=False).astype(int)
    result = result.sort_values("Rank")

    return {
        "normalized": norm_df.round(4),
        "weighted": weighted_df.round(4),
        "result": result,
        "best": result.index[0],
    }


def run_topsis(df, weights, criteria_types):
    w = normalize_weights(weights)
    norm_df = pd.DataFrame(index=df.index)

    # Step 1 & 2: Vector Normalization
    for col in df.columns:
        denom = np.sqrt((df[col] ** 2).sum())
        norm_df[col] = df[col] / denom

    # Step 3: Weighted Normalized Matrix
    weighted_df = pd.DataFrame(index=df.index)
    for col in df.columns:
        weighted_df[col] = norm_df[col] * w[col]

    # Step 4: Find Dream (A+) and Nightmare (A-) solutions
    ideal_best = {}
    ideal_worst = {}
    for col in df.columns:
        if criteria_types[col] == "benefit":
            ideal_best[col] = weighted_df[col].max()
            ideal_worst[col] = weighted_df[col].min()
        else:  # cost
            ideal_best[col] = weighted_df[col].min()
            ideal_worst[col] = weighted_df[col].max()

    # Step 5: Calculate Euclidean distances (S+ and S-)
    s_best = np.sqrt(((weighted_df - pd.Series(ideal_best)) ** 2).sum(axis=1))
    s_worst = np.sqrt(((weighted_df - pd.Series(ideal_worst)) ** 2).sum(axis=1))

    # Step 6: Calculate Closeness Coefficient (C) and rank
    closeness = s_worst / (s_best + s_worst)

    result = pd.DataFrame(index=df.index)
    result["S+ (Dream)"] = s_best.round(4)
    result["S- (Nightmare)"] = s_worst.round(4)
    result["C (Closeness)"] = closeness.round(4)
    result["Rank"] = result["C (Closeness)"].rank(ascending=False).astype(int)
    result = result.sort_values("Rank")

    return {
        "normalized": norm_df.round(4),
        "weighted": weighted_df.round(4),
        "ideal_best": pd.Series(ideal_best).round(4),
        "ideal_worst": pd.Series(ideal_worst).round(4),
        "result": result,
        "best": result.index[0],
    }


def get_demo_data():
    data = {
        "Monthly Cost ($)": [1500, 950, 1100, 500],
        "Migration Time (Days)": [15, 8, 10, 4],
        "System Performance (1-100)": [98, 92, 95, 62],
        "Security Compliance (1-10)": [9.8, 9.4, 9.0, 6.5],
    }
    alternatives = ["AWS", "Microsoft Azure", "Google Cloud", "DigitalOcean"]
    df = pd.DataFrame(data, index=alternatives)
    df.index.name = "Alternative"

    weights = {
        "Monthly Cost ($)": 0.25,
        "Migration Time (Days)": 0.15,
        "System Performance (1-100)": 0.35,
        "Security Compliance (1-10)": 0.25,
    }
    criteria_types = {
        "Monthly Cost ($)": "cost",
        "Migration Time (Days)": "cost",
        "System Performance (1-100)": "benefit",
        "Security Compliance (1-10)": "benefit",
    }
    return df, weights, criteria_types


if __name__ == "__main__":
    df, weights, types = get_demo_data()
    dm = run_decision_matrix(df, weights, types)
    tp = run_topsis(df, weights, types)

    print("=== Decision Matrix Result ===")
    print(dm["result"])
    print("\n=== TOPSIS Result ===")
    print(tp["result"])