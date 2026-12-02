# Agro-LSTM Predictor BPP (versi final)

## Menjalankan (Antigravity / terminal)

```bash
npm install
npm run dev        # buka http://localhost:3000
```

Opsional: isi `GEMINI_API_KEY` di file `.env` untuk fitur penjelasan AI. Tanpa itu, semua fitur lain tetap jalan.

## Cara pakai untuk petugas BPP (tiap bulan)

Bagian BPP ada di **paling atas halaman**; bagian teknis ada di bawah dengan penanda "untuk tim IT".

1. Klik **Isi data bulan ini**, pilih komoditas, tahun, bulan.
2. Isi luas panen, produksi (kuintal, 1 kw = 100 kg), luas rusak, pupuk, harga jual, lalu **Simpan & Perbarui Prediksi**.
3. Baca **Ringkasan** (turun / stabil / naik) dan tabel **Perkiraan bulan depan**. Klik panah di tiap baris untuk rincian.
4. Klik **Unduh laporan Excel** untuk arsip atau rapat.

Cukup catat **satu bulan setiap bulan**. Isi April, perkiraan bergeser ke Mei; isi Mei, bergeser ke Juni.

## Yang ada di dashboard

- **Perkiraan bulan depan** per komoditas dengan bahasa sederhana dan saran singkat.
- **Riwayat perkiraan per bulan**: tercatat otomatis (`data/riwayat_prediksi.json`). Setelah data bulan itu diisi, muncul kolom hasil sebenarnya dan selisihnya.
- **Data & catatan petugas**: semua data yang diisi (`data/riwayat_bpp.json`) dengan kolom catatan yang bisa ditulis langsung (mis. hujan deras, serangan hama).
- **Laporan Excel** (`GET /api/bpp/laporan.xlsx`), 5 lembar: Petunjuk, Rekomendasi, Riwayat Prediksi, Input BPP, Data Dasar. Angka berupa angka asli sehingga bisa difilter dan dihitung di Excel.
- **Arsip laporan otomatis**: setiap data disimpan (atau catatan diubah/dihapus), laporan Excel bulan itu diperbarui sendiri di folder `laporan/` (satu file per bulan perkiraan, mis. `Laporan_Prakiraan_BPP_Mei_2026.xlsx`). File bulan berjalan dibuat otomatis saat dashboard dibuka. Daftar arsip dan tombol unduh ada di bagian bawah panel BPP.
- **Mesin prakiraan** (`forecastEngine.ts`): memakai metode terpilih tiap komoditas dari `konfigurasi_ensemble_revisi.json`, membaca 3 bulan terakhir (data dasar + input BPP).
- **Dataset final** `program_colabs/artefak_model/data_produksi_final.csv`, dibuat dari `data/Data_Produksi_2023_2026_Gabungan.xlsx` oleh `data/bersihkan_data.py`. Tidak ada angka yang dikarang; baris bermasalah hanya diberi penanda `Status_Data`.
- **Endpoint**: `GET /api/bpp/forecast`, `GET /api/bpp/prediksi-riwayat`, `GET|POST /api/bpp/riwayat`, `PATCH|DELETE /api/bpp/riwayat/:id`, `GET /api/bpp/riwayat.csv`, `GET /api/bpp/laporan.xlsx`, `GET /api/bpp/arsip`, `GET /api/bpp/arsip/:nama`.

Cadangkan folder `data/` dan `laporan/` secara berkala (berisi seluruh riwayat dan arsip).

## Catatan penting

- Data dasar 2025 identik dengan 2023, dan Jan-Mar 2026 identik dengan Jan-Mar 2024 (diduga salinan). April-Des 2024 kosong untuk banyak komoditas. Dashboard menandainya; mohon verifikasi ke sumber. Input BPP menimpa data dasar pada bulan yang sama.
- Prakiraan = volume panen bulan tersebut, bukan jadwal tanam. Rata-rata meleset sekitar 39% pada data uji.
- "Bulan perkiraan" utama diambil dari mayoritas komoditas yang lolos uji. Jika baru sebagian komoditas yang diisi, tiap baris tetap menampilkan bulan perkiraannya sendiri.
- 9 komoditas lolos uji model. Komoditas lain hanya perkiraan kasar (rata-rata 3 bulan) dan disembunyikan secara bawaan.
- Metode "nol" pada Buncis dan Kembang Kol diganti campuran bulan terakhir + rata-rata 3 bulan, karena nol hanya menang tipis saat validasi.
- Panel simulasi lama (suhu, hujan, pupuk) masih ada sebagai alat what-if dan memakai riwayat contoh bawaan; bagian Rekomendasi & Riwayat adalah sumber utama untuk BPP.

---

<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: https://ai.studio/apps/3d2c3791-d146-46e5-8ea1-0c5e2cf6d933

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`
# DL_LSTM-agropredict
