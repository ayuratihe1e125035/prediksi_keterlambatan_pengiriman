import heapq
import os
import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FITUR_KAT = [
    "asal",
    "tujuan",
    "jalur",
    "barang",
    "cuaca",
    "periode",
]
FITUR_NUM = ["estimasi"]
KOLOM_FINAL = FITUR_KAT + FITUR_NUM + ["status"]

GRAF_DEFAULT = """asal,tujuan,jalur_utama,jarak,waktu
Kendari,Konawe,Darat,55,1.5
Konawe,Kolaka Timur,Darat,65,2.0
Kolaka Timur,Kolaka,Darat,95,2.5
Kendari,Konawe Selatan,Darat,60,1.8
Konawe Selatan,Bombana,Darat,125,3.5
Kolaka,Bombana,Darat,150,4.0
Kolaka,Kolaka Utara,Darat,165,4.5
Kendari,Muna,Keduanya,140,6.0
Muna,Buton / Bau Bau,Darat,90,3.0
Kendari,Buton / Bau Bau,Keduanya,230,10.0
Buton / Bau Bau,Wakatobi,Keduanya,160,8.0
"""


def persiapkanGraf(graf_path="graf_rute.csv"):
    if not os.path.exists(graf_path):
        with open(graf_path, "w", encoding="utf-8") as f:
            f.write(GRAF_DEFAULT.strip())
    graf = pd.read_csv(graf_path)
    for col in ["asal", "tujuan", "jalur_utama"]:
        graf[col] = graf[col].astype(str).str.strip()
    graf["jarak"] = pd.to_numeric(graf["jarak"], errors="coerce")
    graf["waktu"] = pd.to_numeric(graf["waktu"], errors="coerce")
    return graf.dropna().reset_index(drop=True)


def prosesDataset(csv_path="Dataset Belum Diolah.csv"):
    df_raw = pd.read_csv(csv_path)
    df = (
        df_raw.iloc[:, 1:9].copy()
        if df_raw.shape[1] >= 9
        else df_raw[KOLOM_FINAL].copy()
    )
    df.columns = KOLOM_FINAL
    for col in FITUR_KAT + ["status"]:
        df[col] = df[col].astype(str).str.strip()
    df["estimasi"] = pd.to_numeric(df["estimasi"], errors="coerce")
    df = df.dropna(subset=KOLOM_FINAL)
    df = df[df["estimasi"] > 0]
    df = df[df["status"].isin(["Tepat Waktu", "Terlambat"])].reset_index(
        drop=True
    )
    return df


DF_CLEAN = prosesDataset()
GRAF_DF = persiapkanGraf()
NODES = sorted(set(GRAF_DF["asal"]).union(set(GRAF_DF["tujuan"])))


def latihEvaluasi(k_val):
    k_val = int(k_val)
    X = DF_CLEAN[FITUR_KAT + FITUR_NUM]
    y = (DF_CLEAN["status"] == "Terlambat").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FITUR_KAT),
        ("num", StandardScaler(), FITUR_NUM),
    ])

    pipelines = {
        "HistGradientBoosting": Pipeline(
            [("prep", prep), ("clf", HistGradientBoostingClassifier(random_state=42))]
        ),
        f"KNN (k={k_val})": Pipeline(
            [("prep", prep), ("clf", KNeighborsClassifier(n_neighbors=k_val))]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted, preds = [], {}, {}

    for name, pipe in pipelines.items():
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["precision", "recall", "f1"]
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "5-Fold CV F1": round(float(cv_res["test_f1"].mean()), 4),
            "CV Std": round(float(cv_res["test_f1"].std()), 4),
            "Test Precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "Test Recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "Test F1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        })
        fitted[name] = pipe
        preds[name] = pred

    tabel = pd.DataFrame(rows)
    terbaik = tabel.sort_values(
        by=["Test F1", "5-Fold CV F1"], ascending=False
    ).iloc[0]["Model"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, (m_name, pred) in zip(axes, preds.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            pred,
            display_labels=["Tepat Waktu", "Terlambat"],
            cmap="Blues",
            ax=ax,
        )
        ax.set_title(m_name)
    plt.tight_layout()

    ringkas_md = (
        f"**Data Bersih:** `{len(DF_CLEAN)}` baris | "
        f"**Tepat Waktu:** `{(DF_CLEAN['status'] == 'Tepat Waktu').sum()}` | "
        f"**Terlambat:** `{(DF_CLEAN['status'] == 'Terlambat').sum()}` | "
        f"**Model Terbaik Saat Ini:** `{terbaik}`"
    )
    return ringkas_md, tabel, fig, fitted, terbaik


def jalankanUCS(
    model_pipe, asal, tujuan, barang, cuaca, periode, estimasi, alpha
):
    adj = {}
    semua_ruas = []

    for _, r in GRAF_DF.iterrows():
        waktu = float(r["waktu"])
        row_inp = pd.DataFrame([{
            "asal": r["asal"],
            "tujuan": r["tujuan"],
            "jalur": r["jalur_utama"],
            "barang": barang,
            "cuaca": cuaca,
            "periode": periode,
            "estimasi": float(estimasi),
        }])
        p_late = float(model_pipe.predict_proba(row_inp)[0][1])
        cost = waktu * (1.0 + float(alpha) * p_late)

        semua_ruas.append({
            "Asal": r["asal"],
            "Tujuan": r["tujuan"],
            "Jalur": r["jalur_utama"],
            "Jam Dasar": waktu,
            "P(Terlambat)": round(p_late, 3),
            "Bobot UCS": round(cost, 2),
        })

        adj.setdefault(r["asal"], []).append(
            (r["tujuan"], cost, r["jalur_utama"], p_late, waktu)
        )
        adj.setdefault(r["tujuan"], []).append(
            (r["asal"], cost, r["jalur_utama"], p_late, waktu)
        )

    pq = [(0.0, asal, [asal], [])]
    best = {asal: 0.0}

    while pq:
        curr_cost, node, path, steps = heapq.heappop(pq)
        if node == tujuan:
            return curr_cost, path, pd.DataFrame(steps), pd.DataFrame(semua_ruas)
        if curr_cost > best.get(node, float("inf")):
            continue
        for nxt, c, jlr, p_l, jd in adj.get(node, []):
            nc = curr_cost + c
            if nc < best.get(nxt, float("inf")):
                best[nxt] = nc
                heapq.heappush(
                    pq,
                    (
                        nc,
                        nxt,
                        path + [nxt],
                        steps
                        + [{
                            "Dari": node,
                            "Ke": nxt,
                            "Jalur": jlr,
                            "Jam Dasar": jd,
                            "P(Terlambat)": round(p_l, 3),
                            "Biaya Ruas": round(c, 2),
                        }],
                    ),
                )

    return None, [], pd.DataFrame(), pd.DataFrame(semua_ruas)


def proses_semua(asal, tujuan, barang, cuaca, periode, estimasi, k_val, alpha, model_opsi):
    ringkas_md, tabel_metrik, fig_cm, fitted, terbaik = latihEvaluasi(k_val)

    single_inp = pd.DataFrame([{
        "asal": asal,
        "tujuan": tujuan,
        "jalur": "Keduanya",
        "barang": barang,
        "cuaca": cuaca,
        "periode": periode,
        "estimasi": float(estimasi),
    }])

    model_key = (
        terbaik
        if model_opsi == "Terbaik Otomatis"
        else (
            "HistGradientBoosting"
            if model_opsi == "HistGradientBoosting"
            else f"KNN (k={int(k_val)})"
        )
    )
    p_single = float(fitted[model_key].predict_proba(single_inp)[0][1])
    status_pred = "BERPOTENSI TERLAMBAT" if p_single >= 0.5 else "DIPERKIRAKAN TEPAT WAKTU"

    if asal == tujuan:
        hasil_rute_md = (
            f"### Hasil Prediksi ({model_key})\n"
            f"- **Status Prediksi:** `{status_pred}` (Probabilitas Terlambat: **{p_single:.1%}**)\n"
            f"- Pilih wilayah **Asal** dan **Tujuan** yang berbeda untuk menjalankan **UCS**."
        )
        return ringkas_md, tabel_metrik, fig_cm, hasil_rute_md, pd.DataFrame(), pd.DataFrame()

    total_cost, rute, langkah_df, semua_ruas_df = jalankanUCS(
        fitted[model_key],
        asal,
        tujuan,
        barang,
        cuaca,
        periode,
        estimasi,
        alpha,
    )

    if rute:
        hasil_rute_md = (
            f"### Hasil Prediksi & Optimasi Rute UCS ({model_key})\n"
            f"- **Prediksi Skenario {asal} → {tujuan}:** `{status_pred}` (**{p_single:.1%}**)\n"
            f"- **Rute Optimal UCS:** **{' → '.join(rute)}**\n"
            f"- **Total Bobot Biaya (Penalti α = {alpha}):** **`{total_cost:.2f}`**"
        )
    else:
        hasil_rute_md = (
            f"### Hasil Prediksi ({model_key})\n"
            f"- **Status Prediksi:** `{status_pred}` (**{p_single:.1%}**)\n"
            f"- Jalur antara **{asal}** dan **{tujuan}** tidak ditemukan pada graf."
        )

    return ringkas_md, tabel_metrik, fig_cm, hasil_rute_md, langkah_df, semua_ruas_df


with gr.Blocks(title="Prediksi Keterlambatan & Rute UCS Sultra") as demo:
    gr.Markdown(
        "# Prediksi Potensi Keterlambatan Pengiriman & Optimasi Rute UCS (Sultra)\n"
        "Perbandingan **HistGradientBoosting** & **KNN** yang terhubung ke **Uniform Cost Search (UCS)**."
    )

    with gr.Row():
        asal_in = gr.Dropdown(
            NODES, value="Kendari" if "Kendari" in NODES else NODES[0], label="Wilayah Asal"
        )
        tujuan_in = gr.Dropdown(
            NODES,
            value="Buton / Bau Bau" if "Buton / Bau Bau" in NODES else NODES[-1],
            label="Wilayah Tujuan",
        )
        model_in = gr.Dropdown(
            ["Terbaik Otomatis", "HistGradientBoosting", "KNN"],
            value="Terbaik Otomatis",
            label="Model untuk Bobot UCS",
        )

    with gr.Row():
        barang_in = gr.Dropdown(
            sorted(DF_CLEAN["barang"].unique()), label="Jenis Barang"
        )
        cuaca_in = gr.Dropdown(
            sorted(DF_CLEAN["cuaca"].unique()), label="Kondisi Cuaca"
        )
        periode_in = gr.Dropdown(
            sorted(DF_CLEAN["periode"].unique()), label="Periode Pengiriman"
        )
        est_in = gr.Number(value=2.0, minimum=0.5, maximum=30.0, step=0.5, label="Estimasi Hari")

    with gr.Row():
        k_in = gr.Slider(1, 15, value=5, step=2, label="Nilai k pada KNN")
        alpha_in = gr.Slider(0.0, 4.0, value=1.5, step=0.25, label="Faktor Penalti Risiko UCS (α)")
        btn_proses = gr.Button("Jalankan Analisis & Rute UCS", variant="primary")

    ringkasan_out = gr.Markdown()

    with gr.Tab("Prediksi & Rute UCS"):
        hasil_rute_out = gr.Markdown()
        langkah_out = gr.Dataframe(label="Rincian Ruas Terpilih pada Rute Optimal UCS")
        semua_ruas_out = gr.Dataframe(label="Evaluasi Probabilitas & Bobot Semua Ruas Graf")

    with gr.Tab("Evaluasi Model ML"):
        tabel_out = gr.Dataframe(label="Perbandingan Metrik (5-Fold CV & Data Uji)")
        cm_out = gr.Plot(label="Confusion Matrix")

    with gr.Tab("Etika, Privasi & SDGs"):
        gr.Markdown(
            "- **Privasi Data:** Data dikumpulkan secara anonim tanpa identitas pribadi, sejalan dengan prinsip UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.\n"
            "- **Bias & Risiko Salah Prediksi:** Ukuran data 204 baris dan variasi distribusi tiap wilayah/cuaca dapat memengaruhi akurasi pada kasus tertentu; hasil sistem bersifat pendukung keputusan, bukan keputusan tunggal.\n"
            "- **SDGs:** Mendukung **SDG 9 (Industri, Inovasi, dan Infrastruktur)** serta **SDG 12 (Konsumsi dan Produksi yang Bertanggung Jawab)**."
        )

    inputs_list = [
        asal_in,
        tujuan_in,
        barang_in,
        cuaca_in,
        periode_in,
        est_in,
        k_in,
        alpha_in,
        model_in,
    ]
    outputs_list = [
        ringkasan_out,
        tabel_out,
        cm_out,
        hasil_rute_out,
        langkah_out,
        semua_ruas_out,
    ]

    btn_proses.click(fn=proses_semua, inputs=inputs_list, outputs=outputs_list)
    demo.load(fn=proses_semua, inputs=inputs_list, outputs=outputs_list)

if __name__ == "__main__":
    demo.launch()
