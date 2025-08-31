import pandas as pd
import os

# === CONFIG ===
CSV_PATH = "metadata.csv"  # Update with your actual path
PREPROCESSED_DIR = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed"

# === LOAD ===
df = pd.read_csv(CSV_PATH)

# === FILTER: Keep only CN and AD ===
df = df[df["Research Group"].isin(["CN", "AD"])].copy()

# === ADD ABSOLUTE FILE PATH ===
df["Image ID"] = df["Image ID"].astype(str)
df["Absolute Path"] = df.apply(
    lambda row: os.path.join(PREPROCESSED_DIR, row["Subject ID"], f"{row['Image ID']}.npy"), axis=1
)

# === KEEP ONLY FILES THAT EXIST ===
df = df[df["Absolute Path"].apply(os.path.exists)]

# === FINAL STRUCTURE ===
df_final = df[["Absolute Path", "Subject ID", "Image ID", "Age", "Research Group"]].rename(columns={
    "Research Group": "Research Group"
})

# === SAVE TO CSV ===
df_final.to_csv("metadata_CN_AD_absolute.csv", index=False)
print(f" Saved metadata_CN_AD_absolute.csv with {len(df_final)} entries.")

