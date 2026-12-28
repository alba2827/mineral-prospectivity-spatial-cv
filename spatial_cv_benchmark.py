import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

np.random.seed(42)

def norm_field(size, sigma):
    """Generates a spatially autocorrelated 2D field standardized to mean 0, std 1."""
    raw = gaussian_filter(np.random.normal(0, 1, (size, size)), sigma=sigma)
    return (raw - raw.mean()) / raw.std()

def generate_geological_grid(grid_size=60):
    """Simulates a 2D geophysical survey with spatially autocorrelated features and rare uranium deposits."""
    x, y = np.meshgrid(np.arange(grid_size), np.arange(grid_size))

    # Standardized spatially correlated geophysical layers
    radiometric_u = norm_field(grid_size, sigma=4.0)
    radiometric_th = norm_field(grid_size, sigma=5.0)
    magnetic_anom = norm_field(grid_size, sigma=3.5)
    gravity_anom = norm_field(grid_size, sigma=6.0)
    hidden_trend = norm_field(grid_size, sigma=7.0)

    # Underlying geological favorability score (non-linear interaction + unobserved regional geology)
    favorability = (
        0.55 * radiometric_u
        - 0.25 * radiometric_th
        + 0.35 * magnetic_anom
        + 0.20 * (radiometric_u * magnetic_anom)
        + 0.85 * hidden_trend
    )

    # Top ~5% of cells represent rare uranium deposit zones
    threshold = np.percentile(favorability, 95)
    deposit = (favorability >= threshold).astype(int)

    # Add realistic measurement noise to observed survey features
    df = pd.DataFrame({
        "x": x.ravel(),
        "y": y.ravel(),
        "radiometric_u_ppm": (radiometric_u + np.random.normal(0, 0.25, (grid_size, grid_size))).ravel(),
        "radiometric_th_ppm": (radiometric_th + np.random.normal(0, 0.25, (grid_size, grid_size))).ravel(),
        "magnetic_anom_nt": (magnetic_anom + np.random.normal(0, 0.25, (grid_size, grid_size))).ravel(),
        "gravity_anom_mgal": (gravity_anom + np.random.normal(0, 0.25, (grid_size, grid_size))).ravel(),
        "deposit": deposit.ravel(),
    })

    # Assign 10x10 spatial blocks (36 blocks total) for leak-free Spatial Block CV
    block_size = 10
    df["spatial_block"] = (df["x"] // block_size) * (grid_size // block_size) + (df["y"] // block_size)
    return df, grid_size

def evaluate_cv(name, cv_splitter, X, y, groups=None):
    pr_aucs, roc_aucs, f1s = [], [], []
    splits = cv_splitter.split(X, y, groups) if groups is not None else cv_splitter.split(X, y)

    for train_idx, test_idx in splits:
        model = RandomForestClassifier(
            n_estimators=100, max_depth=8, class_weight="balanced", random_state=42
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[test_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)

        pr_aucs.append(average_precision_score(y.iloc[test_idx], probs))
        roc_aucs.append(roc_auc_score(y.iloc[test_idx], probs))
        f1s.append(f1_score(y.iloc[test_idx], preds, zero_division=0))

    return {
        "Validation Strategy": name,
        "PR-AUC": round(float(np.mean(pr_aucs)), 3),
        "ROC-AUC": round(float(np.mean(roc_aucs)), 3),
        "F1": round(float(np.mean(f1s)), 3),
    }

def main():
    df, grid_size = generate_geological_grid(grid_size=60)
    feature_cols = ["radiometric_u_ppm", "radiometric_th_ppm", "magnetic_anom_nt", "gravity_anom_mgal"]
    X, y, groups = df[feature_cols], df["deposit"], df["spatial_block"]

    results = [
        evaluate_cv(
            "Random Stratified 5-Fold (Leaky)",
            StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            X, y
        ),
        evaluate_cv(
            "Spatial Block 5-Fold (Leak-Free)",
            StratifiedGroupKFold(n_splits=5),
            X, y, groups=groups
        ),
    ]

    res_df = pd.DataFrame(results)
    leakage_gap = round(res_df.loc[0, "PR-AUC"] - res_df.loc[1, "PR-AUC"], 3)

    print("\n=== Mineral Prospectivity Evaluation: Random vs. Spatial Block CV ===")
    print(res_df.to_string(index=False))
    print(f"\nSpatial Leakage Inflation (PR-AUC Gap): +{leakage_gap}")
    res_df.to_csv("benchmark_results.csv", index=False)

    # Diagnostic 2-panel plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    u_map = df["radiometric_u_ppm"].values.reshape(grid_size, grid_size)
    dep_map = df["deposit"].values.reshape(grid_size, grid_size)
    ax1.imshow(u_map, cmap="viridis", origin="lower")
    ax1.contour(dep_map, levels=[0.5], colors="red", linewidths=1.5)
    for b in range(10, grid_size, 10):
        ax1.axhline(b - 0.5, color="white", linestyle="--", linewidth=0.8, alpha=0.7)
        ax1.axvline(b - 0.5, color="white", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.set_title("Simulated Survey: Radiometric U + Deposits (Red)\nwith 10x10 Spatial CV Blocks")
    ax1.set_xlabel("East-West (km)")
    ax1.set_ylabel("North-South (km)")

    metrics = ["PR-AUC", "ROC-AUC", "F1"]
    x_pos = np.arange(len(metrics))
    width = 0.35
    ax2.bar(x_pos - width / 2, [res_df.loc[0, m] for m in metrics], width, label="Random K-Fold (Leaky)", color="tab:red", alpha=0.85)
    ax2.bar(x_pos + width / 2, [res_df.loc[1, m] for m in metrics], width, label="Spatial Block CV (True)", color="tab:blue", alpha=0.85)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Score")
    ax2.set_title("Spatial Leakage Inflation on Rare Mineral Deposits")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("spatial_cv_plot.png", dpi=150)
    print("Saved benchmark_results.csv and spatial_cv_plot.png")

if __name__ == "__main__":
    main()