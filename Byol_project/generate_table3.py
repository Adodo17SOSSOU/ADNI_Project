import os
import pandas as pd

# ========== CONFIG ==========
RESULTS_DIR = "grid_age_e2e_quasiraw"
OUTPUT_TEX_EPOCHS = os.path.join(RESULTS_DIR, "summary_table_epochs.tex")
OUTPUT_TEX_NOEPOCHS = os.path.join(RESULTS_DIR, "summary_table_noepochs.tex")

# ========== COLLECT RESULTS ==========
rows_epochs = []
rows_noepochs = []

for config_folder in sorted(os.listdir(RESULTS_DIR)):
    folder_path = os.path.join(RESULTS_DIR, config_folder)
    summary_file = os.path.join(folder_path, "summary.csv")
    if not os.path.isfile(summary_file):
        continue

    df = pd.read_csv(summary_file)
    if df.empty:
        continue

    row = df.iloc[0].to_dict()
    # Standardize column names
    row["lr"] = float(row["lr"])
    row["weight_decay"] = float(row["weight_decay"])
    row["batch_size"] = int(row["batch_size"])
    row["mae_cn"] = float(row["mae_test_cn"])
    row["mae_ad"] = float(row["mae_test_ad"])
    row["epochs"] = int(row["epochs"])

    # Determine type of grid
    if "_ep" in config_folder:
        rows_epochs.append(row)
    else:
        rows_noepochs.append(row)

print(f"Found {len(rows_epochs)} epoch-grid configs")
print(f"Found {len(rows_noepochs)} no-epoch-grid configs")

# ========== FUNCTION TO GENERATE LATEX ==========
def generate_latex(df, output_file, caption, include_epochs=True):
    if include_epochs:
        df = df.sort_values(by="mae_cn")
        columns = ["lr", "weight_decay", "batch_size", "epochs", "mae_cn", "mae_ad"]
        header = r"LR & WD & BS & Epochs & CN MAE & AD MAE \\"
    else:
        df = df.sort_values(by="mae_cn")
        columns = ["lr", "weight_decay", "batch_size", "mae_cn", "mae_ad"]
        header = r"LR & WD & BS & CN MAE & AD MAE \\"

    latex_lines = [
        r"\begin{table}[h!]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:grid-search-results-age}",
        r"\begin{tabular}{" + "c" * len(columns) + "}",
        r"\toprule",
        header,
        r"\midrule"
    ]

    for _, row in df.iterrows():
        if include_epochs:
            latex_lines.append(
                f"${row['lr']:.1e}$ & ${row['weight_decay']:.1e}$ & {row['batch_size']} & "
                f"{row['epochs']} & {row['mae_cn']:.2f} & {row['mae_ad']:.2f} \\\\"
            )
        else:
            latex_lines.append(
                f"${row['lr']:.1e}$ & ${row['weight_decay']:.1e}$ & {row['batch_size']} & "
                f"{row['mae_cn']:.2f} & {row['mae_ad']:.2f} \\\\"
            )

    latex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ]

    with open(output_file, "w") as f:
        f.write("\n".join(latex_lines))
    print(f"LaTeX table saved to {output_file}")


# ========== GENERATE TWO TABLES ==========
if rows_epochs:
    df_epochs = pd.DataFrame(rows_epochs)
    generate_latex(df_epochs, OUTPUT_TEX_EPOCHS,
                   "Grid search results with epoch variation, sorted by CN MAE.",
                   include_epochs=True)

if rows_noepochs:
    df_noepochs = pd.DataFrame(rows_noepochs)
    generate_latex(df_noepochs, OUTPUT_TEX_NOEPOCHS,
                   "Grid search results without epoch variation, sorted by CN MAE.",
                   include_epochs=False)

