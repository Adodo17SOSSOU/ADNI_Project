import os, pandas as pd
paths = ['data/metadata/train.csv','data/metadata/val.csv','data/metadata/test.csv']
dfs = []
for p in paths:
    if os.path.exists(p):
        df = pd.read_csv(p, dtype={'subject_id':str})
        if 'diagnosis' not in df.columns: continue
        df['diagnosis'] = df['diagnosis'].astype(str).str.upper().str.strip()
        dfs.append(df[['subject_id','diagnosis']])
if not dfs:
    raise SystemExit("No metadata CSVs found.")
df = pd.concat(dfs, ignore_index=True)

# totals
total_scans = len(df)
total_subjects = df['subject_id'].nunique()

# per-diagnosis scans
scan_counts = df['diagnosis'].value_counts()

# per-diagnosis subjects (unique subjects per diagnosis)
subject_counts = (df.drop_duplicates(['subject_id','diagnosis'])
                    .groupby('diagnosis')['subject_id'].nunique())

for diag in ['AD','CN']:
    print(f"{diag} subjects: {int(subject_counts.get(diag,0))}")
    print(f"{diag} scans   : {int(scan_counts.get(diag,0))}")
print(f"Total subjects: {total_subjects}")
print(f"Total scans   : {total_scans}")
PY
