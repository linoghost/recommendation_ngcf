import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

# 1. Wczytanie danych z pliku CSV
sciezka_csv = Path(__file__).resolve().parent / "wyniki_hns_amazon_reviews_2018.csv"
df = pd.read_csv(sciezka_csv)

# Sortowanie według wartości liczbowej procentu (10% -> 50% -> 100%)
df = df.sort_values("Procent_num").reset_index(drop=True)

kategorie = df["Procent_danych"].tolist()
metryki = ["Hit Rate", "MRR", "NDCG", "Recall"]
kolory = ["#4E79A7", "#F28E2B", "#E15759", "#59D87A"]

x = np.arange(len(kategorie))
szerokosc_slupka = 0.18
przesuniecia = [-1.5, -0.5, 0.5, 1.5]

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

for i, (metryka, kolor) in enumerate(zip(metryki, kolory)):
    pozycje = x + przesuniecia[i] * szerokosc_slupka
    slupki = ax.bar(
        pozycje,
        df[metryka],
        width=szerokosc_slupka,
        label=metryka,
        color=kolor,
        edgecolor="none",
        zorder=3,
    )

    for slupek in slupki:
        wysokosc = slupek.get_height()
        ax.annotate(
            f"{wysokosc:.4f}",
            xy=(slupek.get_x() + slupek.get_width() / 2, wysokosc),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

ax.set_title(
    "Wpływ wielkości zbioru danych na metryki ewaluacji (@K=20)\nAmazon Reviews 2018, Semi-HNS",
    fontsize=13,
    pad=15,
)
ax.set_xlabel("Wielkość zbioru danych", fontsize=11, labelpad=8)
ax.set_ylabel("Wartość", fontsize=11, labelpad=8)
ax.set_xticks(x)
ax.set_xticklabels(kategorie, fontsize=10.5)
ax.set_ylim(0, max(df[metryki].max()) * 1.22)
ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
ax.legend(
    title="Metryki",
    labels=metryki,
    loc="upper left",
    frameon=True,
    fontsize=10,
    title_fontsize=10,
)

# Zapis bezpośrednio w katalogu skryptu
wyjscie_png = Path(__file__).resolve().parent / "wplyw_wielkosci_zbioru_HNS.png"
plt.tight_layout()
plt.savefig(wyjscie_png, dpi=300)
print(f"Zapisano wykres w: {wyjscie_png.resolve()}")