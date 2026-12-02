// Membuat laporan Excel (.xlsx) yang mudah dibaca petugas BPP.
import ExcelJS from "exceljs";
import { type ForecastItem, type RiwayatEntry, type DataRow, labelPeriode, periodeUtama } from "./forecastEngine";

export interface RiwayatPrediksiRow {
  periode: string;
  periodeIdx: number;
  komoditas: string;
  prediksiKg: number;
  aktualKg: number | null;
  selisihPct: number | null;
  status: string;
  dicatat: string;
}

const HIJAU = "FF166534";
const ARAH_LABEL: Record<string, string> = {
  turun: "Diperkirakan turun",
  stabil: "Diperkirakan stabil",
  naik: "Diperkirakan naik",
  tidak_andal: "Perlu data lapangan",
};
const ARAH_WARNA: Record<string, string> = {
  turun: "FFFEE2E2",
  stabil: "FFE0F2FE",
  naik: "FFDCFCE7",
  tidak_andal: "FFF1F5F9",
};
const STATUS_LABEL: Record<string, string> = {
  asli: "Data asli",
  input_bpp: "Input BPP",
  diduga_salinan: "Diduga salinan 2023",
  diduga_salinan_2024: "Diduga salinan 2024",
  belum_terisi: "Belum terisi",
};

function header(ws: ExcelJS.Worksheet, row: number) {
  const r = ws.getRow(row);
  r.height = 32;
  r.eachCell((c) => {
    c.font = { bold: true, color: { argb: "FFFFFFFF" } };
    c.fill = { type: "pattern", pattern: "solid", fgColor: { argb: HIJAU } };
    c.alignment = { vertical: "middle", horizontal: "center", wrapText: true };
    c.border = { bottom: { style: "thin", color: { argb: "FF14532D" } } };
  });
}

function judul(ws: ExcelJS.Worksheet, teks: string, sub: string, lebarKolom: number) {
  ws.mergeCells(1, 1, 1, lebarKolom);
  ws.getCell(1, 1).value = teks;
  ws.getCell(1, 1).font = { bold: true, size: 15, color: { argb: HIJAU } };
  ws.mergeCells(2, 1, 2, lebarKolom);
  ws.getCell(2, 1).value = sub;
  ws.getCell(2, 1).font = { italic: true, color: { argb: "FF64748B" } };
  ws.getCell(2, 1).alignment = { wrapText: true, vertical: "top" };
  ws.getRow(2).height = 32;
}

export async function buildLaporan(opts: {
  forecast: ForecastItem[];
  riwayatPrediksi: RiwayatPrediksiRow[];
  riwayat: RiwayatEntry[];
  dataDasar: DataRow[];
}): Promise<Buffer> {
  const wb = new ExcelJS.Workbook();
  wb.creator = "Dashboard Agro-LSTM Predictor BPP";
  wb.created = new Date();
  const periode = periodeUtama(opts.forecast) || "-";
  const dibuat = new Date().toLocaleString("id-ID", { dateStyle: "long", timeStyle: "short" });

  // ---------- 1. Petunjuk ----------
  const p = wb.addWorksheet("Petunjuk", { views: [{ showGridLines: false }] });
  p.columns = [{ width: 28 }, { width: 100 }];
  p.mergeCells("A1:B1");
  p.getCell("A1").value = "Laporan Perkiraan Produksi Hortikultura";
  p.getCell("A1").font = { bold: true, size: 18, color: { argb: HIJAU } };
  p.getCell("A2").value = `Dibuat otomatis oleh dashboard pada ${dibuat}. Perkiraan untuk: ${periode}.`;
  p.getCell("A2").font = { italic: true, color: { argb: "FF64748B" } };
  const petunjuk: [string, string][] = [
    ["Lembar 'Rekomendasi'", "Perkiraan hasil panen bulan depan untuk tiap komoditas, beserta saran singkat."],
    ["Lembar 'Riwayat Prediksi'", "Perkiraan tiap bulan yang tercatat otomatis, dibandingkan dengan hasil panen sebenarnya setelah datanya dimasukkan."],
    ["Lembar 'Input BPP'", "Semua data bulanan yang diisi petugas BPP, termasuk kolom catatan."],
    ["Lembar 'Data Dasar'", "Data produksi 2023–2026 yang dipakai sebagai dasar. Kolom 'Keterangan data' menandai data yang perlu diverifikasi."],
    ["Satuan", "Produksi dalam kilogram (kg). 1 kuintal (kw) = 100 kg."],
    ["Naik / stabil / turun", "Dibandingkan panen bulan terakhir. 'Stabil' berarti berubah kurang dari 10%."],
    ["Seberapa tepat?", "Pada uji data lama, perkiraan rata-rata meleset sekitar 4 dari 10 bagian. Pakai sebagai gambaran arah, bukan angka pasti."],
    ["Perkiraan kasar", "Komoditas yang datanya terlalu sedikit untuk diuji. Angkanya hanya gambaran."],
    ["Perlu diverifikasi", "Sebagian data awal (2025 dan Januari–Maret 2026) sama persis dengan tahun sebelumnya sehingga diduga salinan. Mohon cek ke sumber."],
    ["Cara memperbarui", "Isi data bulan terbaru di dashboard. Perkiraan, riwayat, dan laporan ini ikut diperbarui otomatis."],
  ];
  petunjuk.forEach(([a, b], i) => {
    const r = p.getRow(4 + i);
    r.getCell(1).value = a;
    r.getCell(1).font = { bold: true };
    r.getCell(2).value = b;
    r.getCell(2).alignment = { wrapText: true, vertical: "top" };
    r.getCell(1).alignment = { vertical: "top" };
    r.height = b.length > 95 ? 34 : 20;
  });

  // ---------- 2. Rekomendasi ----------
  const r = wb.addWorksheet("Rekomendasi", { views: [{ state: "frozen", ySplit: 4 }] });
  r.columns = [18, 18, 18, 16, 20, 16, 22, 64, 18, 70].map((width) => ({ width }));
  judul(r, `Rekomendasi Produksi ${periode}`, "Perkiraan hasil panen bulan depan berdasarkan data 3 bulan terakhir. Komoditas yang lolos uji model ditampilkan lebih dulu.", 10);
  const hdr = r.getRow(4);
  ["Komoditas","Bulan data terakhir","Panen terakhir (kg)","Bulan perkiraan","Perkiraan panen (kg)","Naik / turun (%)","Arah","Saran","Tingkat keandalan","Catatan data"].forEach((t, i) => (hdr.getCell(i + 1).value = t));
  header(r, 4);
  opts.forecast.forEach((f, i) => {
    const row = r.getRow(5 + i);
    const tak = f.arah === "tidak_andal";
    row.values = [
      f.komoditas, f.periodeTerakhir, f.terakhirKg, f.periodeTarget,
      tak ? null : f.prediksiKg,
      f.perubahanPct === null || tak ? null : f.perubahanPct / 100,
      ARAH_LABEL[f.arah], f.arahan,
      f.keandalan === "model teruji" ? "Lolos uji model" : "Perkiraan kasar",
      f.peringatan.join(" "),
    ];
    row.getCell(3).numFmt = "#,##0";
    row.getCell(5).numFmt = "#,##0";
    row.getCell(6).numFmt = "+0.0%;-0.0%;0.0%";
    row.getCell(7).fill = { type: "pattern", pattern: "solid", fgColor: { argb: ARAH_WARNA[f.arah] } };
    row.getCell(5).font = { bold: true };
    row.eachCell((c) => (c.alignment = { vertical: "top", wrapText: true }));
    row.getCell(1).font = { bold: true };
  });
  r.autoFilter = { from: { row: 4, column: 1 }, to: { row: 4 + opts.forecast.length, column: 10 } };

  // ---------- 3. Riwayat Prediksi ----------
  const h = wb.addWorksheet("Riwayat Prediksi", { views: [{ state: "frozen", ySplit: 4 }] });
  h.columns = [{ width: 16 }, { width: 18 }, { width: 20 }, { width: 20 }, { width: 18 }, { width: 28 }, { width: 22 }];
  judul(h, "Riwayat Perkiraan per Bulan", "Dicatat otomatis setiap bulan. Kolom 'Hasil sebenarnya' terisi setelah petugas memasukkan data bulan tersebut.", 7);
  const hh = h.getRow(4);
  ["Bulan","Komoditas","Perkiraan (kg)","Hasil sebenarnya (kg)","Selisih (%)","Keterangan","Dicatat"].forEach((t, i) => (hh.getCell(i + 1).value = t));
  header(h, 4);
  [...opts.riwayatPrediksi]
    .sort((a, b) => b.periodeIdx - a.periodeIdx || a.komoditas.localeCompare(b.komoditas))
    .forEach((x, i) => {
      const row = h.getRow(5 + i);
      row.values = [x.periode, x.komoditas, x.prediksiKg, x.aktualKg, x.selisihPct === null ? null : x.selisihPct / 100, x.status, x.dicatat];
      row.getCell(3).numFmt = "#,##0";
      row.getCell(4).numFmt = "#,##0";
      row.getCell(5).numFmt = "+0.0%;-0.0%;0.0%";
      row.eachCell((c) => (c.alignment = { vertical: "top", wrapText: true }));
    });
  if (!opts.riwayatPrediksi.length) h.getCell(5, 1).value = "Belum ada riwayat. Riwayat mulai tercatat otomatis dari dashboard ini.";
  h.autoFilter = { from: { row: 4, column: 1 }, to: { row: 4 + Math.max(1, opts.riwayatPrediksi.length), column: 7 } };

  // ---------- 4. Input BPP ----------
  const b = wb.addWorksheet("Input BPP", { views: [{ state: "frozen", ySplit: 4 }] });
  b.columns = [8, 12, 18, 14, 14, 14, 12, 14, 14, 16, 12, 20, 44].map((width) => ({ width }));
  judul(b, "Data Bulanan yang Diisi Petugas BPP", "Satuan produksi: kilogram. 'Selisih' membandingkan perkiraan sebelumnya dengan hasil sebenarnya.", 13);
  const bh = b.getRow(4);
  ["Tahun","Bulan","Komoditas","Luas panen habis (ha)","Luas panen belum habis (ha)","Luas rusak (ha)","Pupuk (kg)","Harga jual (Rp/kg)","Produksi (kg)","Perkiraan sebelumnya (kg)","Selisih (%)","Dicatat","Catatan petugas"].forEach((t, i) => (bh.getCell(i + 1).value = t));
  header(b, 4);
  [...opts.riwayat]
    .sort((x, y) => y.dibuat.localeCompare(x.dibuat))
    .forEach((e, i) => {
      const row = b.getRow(5 + i);
      row.values = [e.tahun, e.bulan, e.komoditas, e.luasPanenHabis, e.luasPanenBelumHabis, e.luasRusak, e.pupuk, e.hargaJual, e.produksiKg, e.prediksiSebelumnya, e.selisihPct === null ? null : e.selisihPct / 100, new Date(e.dibuat).toLocaleString("id-ID", { dateStyle: "medium", timeStyle: "short" }), e.catatan || ""];
      row.getCell(8).numFmt = "#,##0";
      row.getCell(9).numFmt = "#,##0";
      row.getCell(10).numFmt = "#,##0";
      row.getCell(11).numFmt = "+0.0%;-0.0%;0.0%";
      row.eachCell((c) => (c.alignment = { vertical: "top", wrapText: true }));
    });
  if (!opts.riwayat.length) b.getCell(5, 1).value = "Belum ada data yang diisi.";

  // ---------- 5. Data Dasar ----------
  const d = wb.addWorksheet("Data Dasar", { views: [{ state: "frozen", ySplit: 4 }] });
  d.columns = [{ width: 18 }, { width: 18 }, { width: 18 }, { width: 18 }, { width: 18 }, { width: 24 }];
  judul(d, "Data Produksi Dasar 2023–2026", "Kolom 'Keterangan data' menandai data yang diduga salinan atau belum terisi dan perlu diverifikasi.", 6);
  const dh = d.getRow(4);
  ["Komoditas","Bulan","Produksi (kg)","Luas tanam akhir (ha)","Harga petani (Rp/kg)","Keterangan data"].forEach((t, i) => (dh.getCell(i + 1).value = t));
  header(d, 4);
  [...opts.dataDasar]
    .sort((a, b2) => a.nama.localeCompare(b2.nama) || a.idx - b2.idx)
    .forEach((x, i) => {
      const row = d.getRow(5 + i);
      row.values = [x.nama, labelPeriode(x.idx), x.kg, x.luasTanamAkhir, x.harga, STATUS_LABEL[x.status] ?? x.status];
      row.getCell(3).numFmt = "#,##0";
      row.getCell(5).numFmt = "#,##0";
      if (x.status !== "asli") row.getCell(6).fill = { type: "pattern", pattern: "solid", fgColor: { argb: "FFFEF3C7" } };
    });
  d.autoFilter = { from: { row: 4, column: 1 }, to: { row: 4 + opts.dataDasar.length, column: 6 } };

  return Buffer.from(await wb.xlsx.writeBuffer());
}
