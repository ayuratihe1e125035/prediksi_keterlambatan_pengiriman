# Sistem Prediksi Potensi Keterlambatan Pengiriman & Optimasi Rute UCS (Sulawesi Tenggara)

Aplikasi berbasis **Gradio** untuk memprediksi potensi keterlambatan pengiriman barang di wilayah **Sulawesi Tenggara** menggunakan perbandingan model klasifikasi **HistGradientBoosting** dan **KNN**, yang diintegrasikan dengan algoritma **Uniform Cost Search (UCS)** untuk mencari rute dengan biaya terendah berdasarkan waktu tempuh dasar dan risiko keterlambatan.

---

## 1. Ringkasan Proyek
Pengiriman barang di Sulawesi Tenggara melibatkan kombinasi jalur darat dan penyeberangan/laut antarwilayah serta dipengaruhi oleh faktor seperti kondisi cuaca, jenis barang, periode pengiriman, dan estimasi waktu. Proyek ini membantu mensimulasikan:
- **Prediksi risiko keterlambatan** (`Tepat Waktu` vs `Terlambat`) berbasis data historis tervalidasi (`204` baris data bersih).
- **Optimasi rute UCS** dengan bobot tiap ruas dihitung menggunakan rumus:

$$\text{Bobot UCS} = \text{Jam Dasar} \times \left(1 + \alpha \times P(\text{Terlambat})\right)$$

di mana $\alpha$ adalah faktor penalti risiko keterlambatan yang dapat diatur pengguna.

---

## 2. Struktur File Utama
- `app_gradio.py` — Aplikasi antarmuka Gradio, *pipeline* pelatihan/evaluasi ML, dan pencarian rute UCS.
- `Dataset Belum Diolah.csv` — Dataset pengiriman barang untuk wilayah Sulawesi Tenggara.
- `graf_rute.csv` — Graf ruas rute antarwilayah (dibuat otomatis jika belum tersedia saat aplikasi dijalankan).
- `README.md` — Dokumentasi penggunaan dan ringkasan proyek.

---

## 3. Cara Menjalankan di Komputer Lokal
1. Pastikan **Python** sudah terpasang dan letakkan `app_gradio.py` serta `Dataset Belum Diolah.csv` dalam satu folder yang sama (misalnya `E:\KB_UAS`).
2. Buka **Command Prompt / Terminal** di folder proyek, lalu pasang *library* yang dibutuhkan:
   ```bash
   pip install gradio pandas scikit-learn matplotlib
   ```
   *(Jika `pip` belum dikenali di Windows, gunakan `python -m pip install gradio pandas scikit-learn matplotlib` atau `py -m pip install gradio pandas scikit-learn matplotlib`).*
3. Jalankan aplikasi:
   ```bash
   python app_gradio.py
   ```
4. Buka tautan lokal yang muncul di browser, biasanya:
   ```text
   http://127.0.0.1:7860
   ```

---

## 4. Fitur Utama pada Aplikasi
- **Tab Prediksi & Rute UCS:** mengatur wilayah asal/tujuan, jenis barang, kondisi cuaca, periode pengiriman, estimasi hari, nilai $k$ pada KNN, serta faktor penalti risiko $\alpha$, lalu menampilkan rute optimal UCS dan rincian biaya per ruas.
- **Tab Evaluasi Model ML:** membandingkan **HistGradientBoosting** dan **KNN** menggunakan *5-Fold Stratified Cross-Validation* dan data uji (*precision*, *recall*, *F1-score*, serta *confusion matrix*).
- **Tab Etika, Privasi & SDGs:** memuat catatan tata kelola data, batasan model, dan keterkaitan dengan tujuan pembangunan berkelanjutan.

---

## 5. Etika, Privasi Data, Keterbatasan & SDGs
- **Privasi Data (UU No. 27/2022):** Data diproses secara anonim tanpa mencantumkan identitas pribadi, sejalan dengan prinsip pelindungan data pribadi.
- **Bias & Keterbatasan Model:** Dengan ukuran dataset `204` baris serta variasi kondisi antarwilayah dan cuaca, prediksi model tidak bebas dari kesalahan. Sistem ini berfungsi sebagai **pendukung keputusan**, bukan pengganti pertimbangan operasional di lapangan.
- **Keterkaitan SDGs:**
  - **SDG 9 (Industri, Inovasi, dan Infrastruktur):** pemanfaatan pendekatan analitik dan optimasi rute untuk mendukung efisiensi logistik wilayah.
  - **SDG 12 (Konsumsi dan Produksi yang Bertanggung Jawab):** membantu pengelolaan distribusi barang yang lebih terukur dan mengurangi potensi pemborosan akibat keterlambatan.

---

## 6. Catatan Penggunaan AI & Pembagian Kerja
Bagian konteks wilayah Sulawesi Tenggara, penyiapan dan pengecekan data, perumusan kaitan etika/SDGs, serta penyusunan narasi dokumentasi disusun oleh penulis. Bantuan AI dimanfaatkan pada perancangan struktur aplikasi Gradio, *pipeline* pelatihan dan evaluasi *HistGradientBoosting* serta *KNN*, implementasi pencarian jalur *Uniform Cost Search* (UCS), serta penyesuaian nama variabel/fungsi, dengan seluruh hasil diverifikasi melalui pengujian langsung pada aplikasi.