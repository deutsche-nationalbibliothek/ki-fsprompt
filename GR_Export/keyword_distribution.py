import pandas as pd

df = pd.read_csv("QM_Paket_Harb_sources.csv")

counts = df.groupby("doc_id")["label_id"].nunique().value_counts().sort_index()
distribution = (counts.cumsum() / counts.sum() * 100).round(1)

print("Schlagwortverteilung pro Dokument:")
for n, count in counts.items():
    print(f"{n:2} Schlagwörter: {count:4} Dokumente | kumuliert: {distribution[n]:5.1f}%")
