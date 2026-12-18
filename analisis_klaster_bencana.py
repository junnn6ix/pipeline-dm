"""
Pipeline Data Mining: Klasterisasi Tingkat Kerawanan Bencana Alam
Kabupaten Tasikmalaya (2021-2025) Menggunakan Algoritma K-Means.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Patch
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA

os.makedirs("output_visualisasi", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)

# ==============================================================================
# 1. INTEGRASI DATA (6 FILE CSV BPBD KAB. TASIKMALAYA, 2021-2025)
# ==============================================================================
sumber_data = [
    ("jumlah_kejadian_bencana_alam_tanah_longsor_berdasar_1.csv", "tanah_longsor", "tanah_longsor"),
    ("jumlah_kejadian_bencana_alam_angin_kencang_berdasar_1.csv", "jumlah", "angin_kencang"),
    ("jumlah_kejadian_bencana_alam_banjir_berdasarkan_kecam.csv", "jumlah", "banjir"),
    ("jumlah_kejadian_bencana_alam_kekeringan_berdasarkan_1.csv", "jumlah", "kekeringan"),
    ("jumlah_kejadian_bencana_dan_korban_berdasarkan_kecama.csv", "jumlah", "banjir_bandang"),
    ("jumlah_kejadian_bencana_alam_gempa_bumi_berdasarkan_4.csv", "gempa_bumi", "gempa_bumi"),
]

key_cols = ["bps_kode_kecamatan", "bps_nama_kecamatan", "tahun"]
df_panel = None

for filepath, src_col, target_col in sumber_data:
    df_tmp = pd.read_csv(filepath)
    df_tmp = df_tmp[key_cols + [src_col]].rename(columns={src_col: target_col})
    df_panel = df_tmp if df_panel is None else df_panel.merge(df_tmp, on=key_cols, how="inner")

print("Shape data panel (Kecamatan x Tahun):", df_panel.shape)
print("Missing values:", df_panel.isna().sum().sum(), "| Duplikat:", df_panel.duplicated(subset=key_cols).sum())

# ==============================================================================
# 2. AGREGASI PER KECAMATAN & SELEKSI FITUR
# ==============================================================================
semua_bencana = ["tanah_longsor", "angin_kencang", "banjir", "kekeringan", "banjir_bandang", "gempa_bumi"]
df_kec = df_panel.groupby(["bps_kode_kecamatan", "bps_nama_kecamatan"], as_index=False)[semua_bencana].sum()
df_kec["banjir_total"] = df_kec["banjir"] + df_kec["banjir_bandang"]
df_kec["total_kejadian"] = df_kec[semua_bencana].sum(axis=1)
df_kec.to_csv("output_visualisasi/dataset_bencana_kab_tasikmalaya_2021_2025.csv", index=False)

# Fitur utama hidrometeorologi (menghindari distorsi fitur sangat jarang seperti gempa_bumi & kekeringan)
fitur_klaster = ["tanah_longsor", "angin_kencang", "banjir_total"]
X_scaled = StandardScaler().fit_transform(df_kec[fitur_klaster])

# ==============================================================================
# 3. EVALUASI JUMLAH KLASTER OPTIMAL (K = 2..6)
# ==============================================================================
k_range = list(range(2, 7))
inertias, sil_scores = [], []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

print("\nEvaluasi K (3 Fitur Utama):")
for k, wcss, sil in zip(k_range, inertias, sil_scores):
    print(f"  K={k}: Inertia={wcss:.2f}, Silhouette Score={sil:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(k_range, inertias, marker="o", linewidth=2.2, color="#1f77b4")
axes[0].set_title("Elbow Method (Inertia / WCSS)")
axes[0].set_xlabel("Jumlah Klaster (K)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_xticks(k_range)

axes[1].plot(k_range, sil_scores, marker="s", linewidth=2.2, color="#d62728")
axes[1].axvline(x=3, color="gray", linestyle="--", alpha=0.7, label="K Optimal = 3")
axes[1].set_title("Evaluasi Silhouette Score")
axes[1].set_xlabel("Jumlah Klaster (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(k_range)
axes[1].legend()

plt.tight_layout()
plt.savefig("output_visualisasi/fig_1_elbow_silhouette.png", dpi=300)
plt.close()

# ==============================================================================
# 4. PEMODELAN K-MEANS FINAL (K = 3)
# ==============================================================================
kmeans_final = KMeans(n_clusters=3, random_state=42, n_init=20)
raw_labels = kmeans_final.fit_predict(X_scaled)
sil_overall = silhouette_score(X_scaled, raw_labels)
sil_samples = silhouette_samples(X_scaled, raw_labels)

df_kec["raw_cluster"] = raw_labels
df_kec["silhouette_sample"] = sil_samples.round(4)

# Penamaan klaster berdasarkan karakteristik rata-rata fitur
cluster_means = df_kec.groupby("raw_cluster")[fitur_klaster].mean()
# Identifikasi otomatis berdasarkan profil dominan:
# - Banjir tertinggi -> Rawan Khusus Banjir
# - Tanah longsor tertinggi -> Rawan Tinggi (Longsor & Angin)
# - Sisanya -> Rawan Rendah-Sedang
c_banjir = cluster_means["banjir_total"].idxmax()
c_longsor = cluster_means["tanah_longsor"].idxmax()
c_rendah = [c for c in cluster_means.index if c not in [c_banjir, c_longsor]][0]

label_map = {
    c_rendah: (0, "Klaster 0: Rawan Rendah-Sedang"),
    c_banjir: (1, "Klaster 1: Rawan Tinggi (Dominan Banjir)"),
    c_longsor: (2, "Klaster 2: Rawan Tinggi (Dominan Longsor & Angin)"),
}

df_kec["cluster"] = df_kec["raw_cluster"].map(lambda x: label_map[x][0])
df_kec["kategori_kerawanan"] = df_kec["raw_cluster"].map(lambda x: label_map[x][1])
df_kec = df_kec.drop(columns=["raw_cluster"]).sort_values(["cluster", "total_kejadian"], ascending=[True, False])

df_kec.to_csv("output_visualisasi/hasil_klaster_kecamatan.csv", index=False)

profil = (
    df_kec.groupby(["cluster", "kategori_kerawanan"])
    .agg(
        jumlah_kecamatan=("bps_nama_kecamatan", "count"),
        rata_tanah_longsor=("tanah_longsor", "mean"),
        rata_angin_kencang=("angin_kencang", "mean"),
        rata_banjir_total=("banjir_total", "mean"),
        rata_total_kejadian=("total_kejadian", "mean"),
        rata_silhouette=("silhouette_sample", "mean"),
    )
    .round(2)
    .reset_index()
)
profil.to_csv("output_visualisasi/ringkasan_profil_klaster.csv", index=False)

print(f"\nSilhouette Score Final (K=3): {sil_overall:.4f}")
print("\nProfil Tiap Klaster:")
print(profil.to_string(index=False))

print("\nDaftar Anggota Kecamatan Tiap Klaster:")
for c_id, grp in df_kec.groupby("cluster"):
    nama_kat = grp["kategori_kerawanan"].iloc[0]
    kecs = ", ".join(grp["bps_nama_kecamatan"].tolist())
    print(f"  {nama_kat} ({len(grp)} kec): {kecs}")

# ==============================================================================
# 5. VISUALISASI HASIL (PCA 2D, HEATMAP PROFIL, TOP 10 KECAMATAN)
# ==============================================================================
palette = {0: "#2ca02c", 1: "#1f77b4", 2: "#d62728"}

# Grafik 2: PCA 2D Scatter Plot
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
df_kec["pca1"] = coords[:, 0]
df_kec["pca2"] = coords[:, 1]

plt.figure(figsize=(10, 6.5))
for c_id in sorted(df_kec["cluster"].unique()):
    sub = df_kec[df_kec["cluster"] == c_id]
    plt.scatter(
        sub["pca1"],
        sub["pca2"],
        s=90,
        color=palette[c_id],
        label=sub["kategori_kerawanan"].iloc[0],
        alpha=0.85,
        edgecolors="black",
        linewidth=0.6,
    )

# Anotasi kecamatan representatif dengan posisi rapi agar tidak bertumpuk
anotasi_kustom = {
    "SALAWU": (8, -4),
    "CISAYONG": (-48, 8),
    "SODONGHILIR": (8, 6),
    "CIGALONTANG": (8, 4),
    "CIPATUJAH": (8, -10),
    "KARANGNUNGGAL": (8, -10),
    "SUKARESIK": (-20, 10),
    "SUKAHENING": (8, -8),
    "PARUNGPONTENG": (-10, 10),
    "SUKARAME": (8, 4),
}
for _, row in df_kec.iterrows():
    nama = row["bps_nama_kecamatan"]
    if nama in anotasi_kustom:
        dx, dy = anotasi_kustom[nama]
        plt.annotate(
            nama.title(),
            (row["pca1"], row["pca2"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
        )

var_exp = pca.explained_variance_ratio_ * 100
plt.title(f"Sebaran Klaster Kerawanan Bencana Kabupaten Tasikmalaya (PCA 2D)")
plt.xlabel(f"PC 1 ({var_exp[0]:.1f}% Variansi)")
plt.ylabel(f"PC 2 ({var_exp[1]:.1f}% Variansi)")
plt.legend(loc="best", frameon=True)
plt.tight_layout()
plt.savefig("output_visualisasi/fig_2_pca_clusters.png", dpi=300)
plt.close()

# Grafik 3: Heatmap Profil Rata-rata Klaster
heat_df = profil.set_index("kategori_kerawanan")[["rata_tanah_longsor", "rata_angin_kencang", "rata_banjir_total"]]
heat_df.columns = ["Tanah Longsor", "Angin Kencang", "Banjir Total"]

plt.figure(figsize=(8.5, 4))
sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.8)
plt.title("Heatmap Rata-Rata Kejadian Bencana per Klaster (2021-2025)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("output_visualisasi/fig_3_heatmap_profil_klaster.png", dpi=300)
plt.close()

# Grafik 4: Top 10 Kecamatan dengan Kejadian Bencana Tertinggi
top10 = df_kec.sort_values("total_kejadian", ascending=False).head(10).sort_values("total_kejadian")
colors_top10 = [palette[c] for c in top10["cluster"]]

plt.figure(figsize=(10, 5.5))
bars = plt.barh(top10["bps_nama_kecamatan"].str.title(), top10["total_kejadian"], color=colors_top10, edgecolor="black", linewidth=0.5)
for bar in bars:
    w = bar.get_width()
    plt.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=9.5)
plt.title("10 Kecamatan dengan Total Kejadian Bencana Tertinggi (2021-2025)")
plt.xlabel("Total Kejadian Bencana (Kali)")
plt.xlim(0, top10["total_kejadian"].max() * 1.12)
plt.tight_layout()
plt.savefig("output_visualisasi/fig_4_top10_kecamatan.png", dpi=300)
plt.close()

# ==============================================================================
# 6. PETA SEBARAN KLASTER KABUPATEN TASIKMALAYA (39 KECAMATAN)
# ==============================================================================
with open("Provinsi Jawa Barat-KECAMATAN.geojson", "r", encoding="utf-8") as f:
    geojson_jabar = json.load(f)

tasik_features = [
    ft for ft in geojson_jabar["features"]
    if ft["properties"].get("kode_kk") == "32.06"
]

# Kamus pencocokan nama kecamatan tanpa spasi -> data klaster
klaster_lookup = {
    row["bps_nama_kecamatan"].upper().replace(" ", ""): row
    for _, row in df_kec.iterrows()
}

fig, ax = plt.subplots(figsize=(11, 10))
all_lons, all_lats = [], []

for ft in tasik_features:
    nama_geo = ft["properties"]["kecamatan"].upper().strip()
    key_norm = nama_geo.replace(" ", "")
    row_info = klaster_lookup.get(key_norm)
    c_id = int(row_info["cluster"]) if row_info is not None else 0
    warna = palette[c_id]

    geom = ft["geometry"]
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]

    # Ambil poligon terluar terbesar untuk penempatan label nama kecamatan
    largest_ring = None
    max_pts = -1
    for poly in polys:
        outer_ring = poly[0]
        pts = np.array(outer_ring)[:, :2]
        all_lons.extend(pts[:, 0])
        all_lats.extend(pts[:, 1])
        patch = MplPolygon(pts, closed=True, facecolor=warna, edgecolor="#ffffff", linewidth=0.9, alpha=0.85)
        ax.add_patch(patch)
        if len(pts) > max_pts:
            max_pts = len(pts)
            largest_ring = pts

    if largest_ring is not None:
        cx, cy = largest_ring[:, 0].mean(), largest_ring[:, 1].mean()
        ax.text(
            cx,
            cy,
            nama_geo.title(),
            fontsize=6.3,
            ha="center",
            va="center",
            color="#111111",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.6),
        )

ax.set_xlim(min(all_lons) - 0.03, max(all_lons) + 0.03)
ax.set_ylim(min(all_lats) - 0.03, max(all_lats) + 0.03)
ax.set_aspect(1.0 / np.cos(np.radians(-7.4)))  # Koreksi aspek rasio lintang Kab. Tasikmalaya
ax.set_xlabel("Garis Bujur (Longitude)")
ax.set_ylabel("Garis Lintang (Latitude)")
ax.set_title("Peta Sebaran Klaster Kerawanan Bencana Alam Kabupaten Tasikmalaya (2021-2025)", fontsize=12.5, fontweight="bold", pad=12)

legend_handles = [
    Patch(facecolor=palette[0], edgecolor="black", alpha=0.85, label="Klaster 0: Rawan Rendah-Sedang (24 Kec)"),
    Patch(facecolor=palette[1], edgecolor="black", alpha=0.85, label="Klaster 1: Rawan Tinggi - Dominan Banjir (3 Kec)"),
    Patch(facecolor=palette[2], edgecolor="black", alpha=0.85, label="Klaster 2: Rawan Tinggi - Dominan Longsor & Angin (12 Kec)"),
]
ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=8.8, title="Kategori Klaster", title_fontsize=9.5)
ax.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()
plt.savefig("output_visualisasi/fig_5_peta_klaster_tasikmalaya.png", dpi=300)
plt.close()

print("\nSemua output CSV dan 5 grafik visualisasi (termasuk peta) berhasil disimpan di folder 'output_visualisasi/'.")
