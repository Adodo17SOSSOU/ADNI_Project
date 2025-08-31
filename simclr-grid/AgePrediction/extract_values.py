import os
import pandas as pd

results_dir = "grid_results_feature"
output_tex = "mlp_grid_results_table.tex"
rows = []

for run_name in os.listdir(results_dir):
    if not run_name.startswith("lr"):
        continue

    summary_file = os.path.join(results_dir, run_name, "summary.csv")
    if os.path.isfile(summary_file):
        df = pd.read_csv(summary_file)
        df.columns = df.columns.str.strip()

        lr = float(df["lr"].iloc[0])
        wd = float(df["weight_decay"].iloc[0])
        bs = int(df["batch_size"].iloc[0])
        mae_cn = float(df["mae_test_cn"].iloc[0])
        mae_ad = float(df["mae_test_ad"].iloc[0])

        rows.append({
            "Config": run_name,
            "LR": f"\\num{{{lr:.1e}}}",
            "Weight Decay": f"\\num{{{wd:.1e}}}",
            "Batch Size": bs,
            "MAE CN": f"{mae_cn:.2f}",
            "MAE AD": f"{mae_ad:.2f}"
        })

df_results = pd.DataFrame(rows)
df_results = df_results.sort_values(by=["LR", "Weight Decay", "Batch Size"]).reset_index(drop=True)

# Export to LaTeX
with open(output_tex, "w") as f:
    f.write(df_results.to_latex(index=False, escape=False))

print(f"✅ LaTeX table saved to: {output_tex}")
