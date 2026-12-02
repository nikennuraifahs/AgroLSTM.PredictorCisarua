// Mesin prakiraan produksi bulan depan (dipakai server.ts).
// Memakai metode terpilih per komoditas dari konfigurasi_ensemble_revisi.json
// (lag1, rolling3, seasonal_pos_median, blend_lag_roll). Semua komoditas lain
// diberi perkiraan kasar (rata-rata 3 bulan) dan ditandai keandalan rendah.
import fs from "fs";

export const BULAN = [
  "Januari", "Februari", "Maret", "April", "Mei", "Juni",
  "Juli", "Agustus", "September", "Oktober", "November", "Desember",
];

export type StatusData =
  | "asli"
  | "input_bpp"
  | "diduga_salinan"
  | "diduga_salinan_2024"
  | "belum_terisi";

export interface DataRow {
  nama: string;
  idx: number; // tahun*12 + (bulan-1)
  kg: number;
  luasTanamAkhir: number;
  harga: number;
  status: StatusData;
}

export interface RiwayatEntry {
  id: string;
  komoditas: string;
  tahun: number;
  bulan: string;
  luasPanenHabis: number;
  luasPanenBelumHabis: number;
  produksiHabisKw: number;
  produksiBelumHabisKw: number;
  luasRusak: number;
  luasTanamAwal?: number;
  luasTambahTanam?: number;
  pupuk: number;
  hargaJual: number;
  produksiKg: number;
  prediksiSebelumnya: number | null;
  selisihPct: number | null;
  catatan?: string;
  dibuat: string;
}

// Catatan prakiraan yang tersimpan otomatis tiap bulan (riwayat prediksi).
export interface PrediksiSnapshot {
  id: string;
  komoditas: string;
  periodeIdx: number;
  periode: string;
  prediksiKg: number;
  arah: string;
  perubahanPct: number | null;
  metodeLabel: string;
  dibuat: string;
  diperbarui: string;
}

export type Arah = "naik" | "stabil" | "turun" | "tidak_andal";

export interface ForecastItem {
  komoditas: string;
  metode: string;
  metodeLabel: string;
  keandalan: "model teruji" | "perkiraan kasar";
  periodeTerakhir: string;
  periodeTarget: string;
  targetIdx: number;
  terakhirKg: number;
  tigaBulan: { periode: string; kg: number | null; status: StatusData | "kosong" }[];
  prediksiKg: number;
  perubahanPct: number | null;
  arah: Arah;
  arahan: string;
  luasTanamAkhir: number | null;
  harga: number | null;
  peringatan: string[];
}

export const labelPeriode = (idx: number) => `${BULAN[idx % 12]} ${Math.floor(idx / 12)}`;
export const idxFrom = (tahun: number, bulanNama: string) => tahun * 12 + Math.max(0, BULAN.indexOf(bulanNama));

const METODE_LABEL: Record<string, string> = {
  lag1: "Sama dengan bulan terakhir",
  rolling3: "Rata-rata 3 bulan terakhir",
  seasonal_pos_median: "Median bulan yang sama di tahun-tahun sebelumnya",
  seasonal_median: "Median bulan yang sama di tahun-tahun sebelumnya",
  blend_lag_roll: "Campuran bulan terakhir dan rata-rata 3 bulan",
};

export function parseCsv(path: string): DataRow[] {
  const text = fs.readFileSync(path, "utf8").replace(/\r/g, "");
  const lines = text.split("\n").filter(Boolean);
  const head = lines[0].split(",");
  const col = (n: string) => head.indexOf(n);
  const iNama = col("Nama"), iTahun = col("Tahun"), iBulan = col("Bulan_num");
  const iKg = col("Produksi_kg"), iLuas = col("Luas_Tan_Akhir"), iHarga = col("Harga_Jual_Petani_RpKg"), iSt = col("Status_Data");
  return lines.slice(1).map((l) => {
    const c = l.split(",");
    return {
      nama: c[iNama],
      idx: Number(c[iTahun]) * 12 + (Number(c[iBulan]) - 1),
      kg: Number(c[iKg]) || 0,
      luasTanamAkhir: Number(c[iLuas]) || 0,
      harga: Number(c[iHarga]) || 0,
      status: (c[iSt] as StatusData) || "asli",
    };
  });
}

export function loadMethodChoices(path: string): Record<string, string> {
  try {
    const cfg = JSON.parse(fs.readFileSync(path, "utf8"));
    const out: Record<string, string> = {};
    for (const c of cfg.choices || []) out[c.Nama] = c.metode_terpilih;
    return out;
  } catch {
    return {};
  }
}

const median = (a: number[]) => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const TRUSTED = new Set<StatusData>(["asli", "input_bpp"]);

// Gabungkan dataset dengan input BPP (input BPP menimpa bulan yang sama).
export function buildSeries(rows: DataRow[], riwayat: RiwayatEntry[], nama: string) {
  const map = new Map<number, DataRow>();
  for (const r of rows) if (r.nama.toLowerCase() === nama.toLowerCase()) map.set(r.idx, r);
  for (const e of riwayat) {
    if (e.komoditas.toLowerCase() !== nama.toLowerCase()) continue;
    const idx = idxFrom(e.tahun, e.bulan);
    map.set(idx, { nama, idx, kg: e.produksiKg, luasTanamAkhir: map.get(idx)?.luasTanamAkhir ?? 0, harga: e.hargaJual, status: "input_bpp" });
  }
  return map;
}

function predict(map: Map<number, DataRow>, targetIdx: number, metode: string) {
  const notes: string[] = [];
  const win = [targetIdx - 3, targetIdx - 2, targetIdx - 1].map((i) => map.get(i));
  const present = win.filter(Boolean) as DataRow[];
  if (present.length < 3) notes.push("Ada bulan dalam 3 bulan terakhir yang belum diisi.");
  const vals = present.map((r) => r.kg);
  const last = map.get(targetIdx - 1)?.kg ?? vals[vals.length - 1] ?? 0;
  const roll = mean(vals);
  const seasonalPool = [...map.values()].filter((r) => r.idx < targetIdx && r.idx % 12 === targetIdx % 12 && r.kg > 0 && TRUSTED.has(r.status)).map((r) => r.kg);
  let used = metode;
  let value = 0;

  if (metode === "zero") {
    // Metode "nol" pada model hanya menang tipis di validasi; jangan dipakai sebagai prakiraan nyata.
    used = "blend_lag_roll";
    notes.push("Model hanya menghasilkan nilai nol untuk komoditas ini; diganti campuran bulan terakhir dan rata-rata 3 bulan.");
  }
  if (used === "seasonal_pos_median" || used === "seasonal_median") {
    if (seasonalPool.length) value = median(seasonalPool);
    else {
      used = "blend_lag_roll";
      notes.push("Belum ada data terverifikasi untuk bulan yang sama; memakai campuran bulan terakhir dan rata-rata 3 bulan.");
    }
  }
  if (used === "lag1") value = last;
  else if (used === "rolling3") value = roll;
  else if (used === "blend_lag_roll") value = 0.5 * last + 0.5 * roll;
  return { value: Math.max(0, Math.round(value)), used, notes, win };
}

export function forecastCommodity(
  nama: string,
  rows: DataRow[],
  riwayat: RiwayatEntry[],
  choices: Record<string, string>,
  atTargetIdx?: number
): ForecastItem | null {
  const map = buildSeries(rows, riwayat, nama);
  if (!map.size) return null;
  const lastIdx = atTargetIdx !== undefined ? atTargetIdx - 1 : Math.max(...map.keys());
  const target = lastIdx + 1;
  const sub = new Map([...map].filter(([i]) => i <= lastIdx));
  const modelled = nama in choices;
  const metode = modelled ? choices[nama] : "rolling3";
  const { value, used, notes, win } = predict(sub, target, metode);
  const lastRow = sub.get(lastIdx);
  const terakhirKg = lastRow?.kg ?? 0;
  const peringatan = [...notes];
  if (!modelled) peringatan.push("Komoditas ini tidak lolos syarat pemodelan (kurang dari 30 bulan berisi panen); angka hanya perkiraan kasar.");
  if (win.some((r) => r && !TRUSTED.has(r.status))) peringatan.push("Sebagian data 3 bulan terakhir diduga salinan tahun lalu atau belum terisi; mohon verifikasi ke sumber.");

  let pct: number | null = null;
  if (terakhirKg > 0) pct = ((value - terakhirKg) / terakhirKg) * 100;
  const recentPositive = win.some((r) => r && r.kg > 0);
  let arah: Arah;
  if (!recentPositive || value === 0) arah = "tidak_andal";
  else if (pct === null) arah = "naik";
  else if (pct > 10) arah = "naik";
  else if (pct < -10) arah = "turun";
  else arah = "stabil";

  const arahan: Record<Arah, string> = {
    turun: "Pasokan diperkirakan berkurang. Pertimbangkan menjaga atau menambah luas tanam sesuai ketersediaan air dan benih.",
    stabil: "Pasokan diperkirakan stabil. Pertahankan luas tanam yang ada.",
    naik: "Panen diperkirakan meningkat. Pantau harga, karena pasokan melimpah dapat menekan harga.",
    tidak_andal: "Belum ada prakiraan yang bisa diandalkan. Gunakan data lapangan.",
  };

  return {
    komoditas: nama,
    metode: used,
    metodeLabel: METODE_LABEL[used] ?? used,
    keandalan: modelled ? "model teruji" : "perkiraan kasar",
    periodeTerakhir: labelPeriode(lastIdx),
    periodeTarget: labelPeriode(target),
    targetIdx: target,
    terakhirKg,
    tigaBulan: [lastIdx - 2, lastIdx - 1, lastIdx].map((i) => {
      const r = sub.get(i);
      return { periode: labelPeriode(i), kg: r ? r.kg : null, status: r ? r.status : ("kosong" as const) };
    }),
    prediksiKg: value,
    perubahanPct: pct === null ? null : Math.round(pct * 10) / 10,
    arah,
    arahan: arahan[arah],
    luasTanamAkhir: lastRow?.luasTanamAkhir ?? null,
    harga: lastRow?.harga ? Math.round(lastRow.harga) : null,
    peringatan,
  };
}

// Bulan perkiraan utama = bulan yang dituju kebanyakan komoditas yang lolos uji (seri: yang paling awal).
export function periodeUtama(items: ForecastItem[]): string {
  const pool = items.filter((i) => i.keandalan === "model teruji");
  const src = pool.length ? pool : items;
  const hitung = new Map<number, number>();
  for (const i of src) hitung.set(i.targetIdx, (hitung.get(i.targetIdx) ?? 0) + 1);
  let best = -1, n = 0;
  for (const [idx, c] of [...hitung].sort((a, b) => a[0] - b[0])) if (c > n) { best = idx; n = c; }
  return best >= 0 ? labelPeriode(best) : "";
}

export function forecastAll(rows: DataRow[], riwayat: RiwayatEntry[], choices: Record<string, string>): ForecastItem[] {
  const names = [...new Set([...rows.map((r) => r.nama), ...riwayat.map((e) => e.komoditas)])];
  const out = names
    .map((n) => forecastCommodity(n, rows, riwayat, choices))
    .filter((x): x is ForecastItem => x !== null);
  // Model teruji lebih dulu, lalu perubahan terbesar (turun) di atas.
  return out.sort((a, b) => {
    if (a.keandalan !== b.keandalan) return a.keandalan === "model teruji" ? -1 : 1;
    return (a.perubahanPct ?? 0) - (b.perubahanPct ?? 0);
  });
}
