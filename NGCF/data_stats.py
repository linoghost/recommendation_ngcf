import os
import pandas as pd


DATASETS = [
    {
        "name": "MovieLens 20M",
        "path": os.path.join("archive", "movielens", "rating.csv"),
        "cols": ["userId", "movieId", "rating"],
    },
    {
        "name": "Yelp2018",
        "path": os.path.join("archive", "yelp", "yelp_review.csv"),
        "cols": ["user_id", "business_id", "stars"],
    },
    {
        "name": "Amazon Reviews 2018",
        "path": os.path.join("archive", "amazon_reviews", "amazon_reviews.csv"),
        "cols": ["userName", "itemName", "rating"],
    },
]

def calc_sparsity(n_interactions, n_users, n_items):
    return (1.0 - (n_interactions / (n_users * n_items))) * 100

def analyze_dataset(name, file_path, cols):
    if not os.path.exists(file_path):
        print(f"[BŁĄD] Nie znaleziono pliku: {file_path}")
        return

    u_col, i_col, r_col = cols
    df = pd.read_csv(file_path, usecols=cols, low_memory=False)

    df[r_col] = pd.to_numeric(df[r_col], errors="coerce")
    df_clean = df.dropna(subset=[u_col, i_col, r_col]).copy()

    raw_users = df_clean[u_col].nunique()
    raw_items = df_clean[i_col].nunique()
    raw_interactions = len(df_clean)
    raw_sparsity = calc_sparsity(raw_interactions, raw_users, raw_items)

    #filtrowanie interakcji w których ocena >= 4.0
    df_filtered = df_clean[df_clean[r_col] >= 4.0].copy()
    filt_users = df_filtered[u_col].nunique()
    filt_items = df_filtered[i_col].nunique()
    filt_interactions = len(df_filtered)
    filt_sparsity = calc_sparsity(filt_interactions, filt_users, filt_items)

    print(f"\n{name}")
    print(
        f"Przed filtracją:\n"
        f" --Użytkownicy: {raw_users:,}\n"
        f" --Przedmioty: {raw_items:,}\n"
        f" --Oceny: {raw_interactions:,}\n"
        f" --Rzadkość: {raw_sparsity:.4f}%\n"
    )
    print(
        f"Po filtracji (ocena >= 4.0):\n"
        f" --Użytkownicy: {filt_users:,}\n"
        f" --Przedmioty: {filt_items:,}\n"
        f" --Interakcje: {filt_interactions:,}\n"
        f" --Rzadkość: {filt_sparsity:.4f}%\n"
    )


if __name__ == "__main__":
    for ds in DATASETS:
        analyze_dataset(ds["name"], ds["path"], ds["cols"])