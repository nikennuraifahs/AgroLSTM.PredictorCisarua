// Rekap bulanan format RSPH-SBS (Tanaman Sayuran dan Buah-buahan Semusim) per kecamatan.
import ExcelJS from "exceljs";
import { BULAN, idxFrom, type RiwayatEntry } from "./forecastEngine";

// 26 komoditas sesuai formulir resmi (urutan & kode tetap)
export const DAFTAR_RSPH: { kode: string; nama: string; satuan: string; alias?: string[] }[] = [
  { kode: "BWD", nama: "Bawang Daun", satuan: "Hektar" },
  { kode: "BMR", nama: "Bawang Merah", satuan: "Hektar" },
  { kode: "BPT", nama: "Bawang Putih", satuan: "Hektar" },
  { kode: "KBK", nama: "Kembang Kol", satuan: "Hektar" },
  { kode: "KTG", nama: "Kentang", satuan: "Hektar" },
  { kode: "KBS", nama: "Kubis", satuan: "Hektar" },
  { kode: "SWI", nama: "Petsai/Sawi", satuan: "Hektar" },
  { kode: "WTL", nama: "Wortel", satuan: "Hektar" },
  { kode: "BYMSY", nama: "Bayam", satuan: "Hektar" },
  { kode: "BCS", nama: "Buncis", satuan: "Hektar" },
  { kode: "CBBTW", nama: "Cabai Besar", satuan: "Hektar" },
  { kode: "CBBKR", nama: "Cabai Keriting", satuan: "Hektar" },
  { kode: "CRW", nama: "Cabai Rawit", satuan: "Hektar" },
  { kode: "JMRTR", nama: "Jamur Tiram", satuan: "M2" },
  { kode: "JMRMR", nama: "Jamur Merang", satuan: "M2" },
  { kode: "JMRLL", nama: "Jamur Lainnya", satuan: "M2" },
  { kode: "KCGPJ", nama: "Kacang Panjang", satuan: "Hektar" },
  { kode: "LBUSI", nama: "Labu Siam", satuan: "Hektar" },
  { kode: "KKG", nama: "Kangkung", satuan: "Hektar" },
  { kode: "PPR", nama: "Paprika", satuan: "Hektar" },
  { kode: "TMN", nama: "Mentimun", satuan: "Hektar" },
  { kode: "TRG", nama: "Terung", satuan: "Hektar" },
  { kode: "TMT", nama: "Tomat", satuan: "Hektar" },
  { kode: "MLN", nama: "Melon", satuan: "Hektar" },
  { kode: "SMK", nama: "Semangka", satuan: "Hektar" },
  { kode: "SBR", nama: "Stroberi", satuan: "Hektar" },
];

const norm = (s: string) => s.toLowerCase().replace(/\s*\(.*?\)\s*/g, "").replace(/[^a-z0-9]+/g, "");
export const cocok = (a: string, b: string) => norm(a) === norm(b);

// Luas tanam akhir = luas akhir bulan lalu - panen habis - rusak + tambah tanam
export const hitungAkhir = (e: Pick<RiwayatEntry, "luasPanenHabis" | "luasRusak"> & { luasTanamAwal?: number; luasTambahTanam?: number }) =>
  Math.max(0, Math.round(((e.luasTanamAwal ?? 0) - e.luasPanenHabis - e.luasRusak + (e.luasTambahTanam ?? 0)) * 100) / 100);

export function statusRekap(riwayat: RiwayatEntry[], tahun: number, bulan: string) {
  const idx = idxFrom(tahun, bulan);
  const terisi: string[] = [];
  const akhirBulanLalu: Record<string, number> = {};
  for (const k of DAFTAR_RSPH) {
    if (riwayat.some((e) => cocok(e.komoditas, k.nama) && idxFrom(e.tahun, e.bulan) === idx)) terisi.push(k.nama);
    const prev = riwayat.find((e) => cocok(e.komoditas, k.nama) && idxFrom(e.tahun, e.bulan) === idx - 1);
    if (prev) akhirBulanLalu[k.nama] = hitungAkhir(prev as any) || (prev as any).luasTanamAkhir || 0;
  }
  return { total: DAFTAR_RSPH.length, terisi, akhirBulanLalu };
}

export async function buildRekapRSPH(riwayat: RiwayatEntry[], tahun: number, bulan: string, kecamatan = "CISARUA"): Promise<Buffer> {
  const wb = new ExcelJS.Workbook();
  const ws = wb.addWorksheet("RSPH-SBS", { pageSetup: { orientation: "landscape", fitToPage: true, fitToWidth: 1, fitToHeight: 0 } });
  const widths = [5, 9, 20, 9, 10, 11, 10, 10, 9, 11, 10, 11, 12, 12];
  widths.forEach((w, i) => (ws.getColumn(i + 1).width = w));
  const tipis = { top: { style: "thin" }, left: { style: "thin" }, bottom: { style: "thin" }, right: { style: "thin" } } as const;
  const tengah = { vertical: "middle", horizontal: "center", wrapText: true } as const;

  ws.mergeCells("A1:B2"); ws.getCell("A1").value = "KEMENTERIAN PERTANIAN\nBADAN PUSAT STATISTIK";
  ws.getCell("A1").font = { size: 8, bold: true }; ws.getCell("A1").alignment = { wrapText: true, vertical: "middle" };
  ws.mergeCells("C1:N1"); ws.getCell("C1").value = "REKAP TANAMAN SAYURAN DAN BUAH BUAHAN SEMUSIM";
  ws.mergeCells("C2:N2"); ws.getCell("C2").value = "RSPH-SBS DI KECAMATAN " + kecamatan;
  ws.mergeCells("C3:N3"); ws.getCell("C3").value = `Bulan ${bulan} Tahun ${tahun}`;
  for (const a of ["C1", "C2"]) { ws.getCell(a).font = { bold: true, size: 12 }; ws.getCell(a).alignment = tengah; }
  ws.getCell("C3").font = { italic: true, size: 9 }; ws.getCell("C3").alignment = tengah;

  const info: [string, string, string][] = [["Provinsi", "JAWA BARAT", "32"], ["Kabupaten", "BANDUNG BARAT", "17"], ["Kecamatan", kecamatan, "130"]];
  info.forEach(([k, v, kode], i) => {
    const r = 4 + i;
    ws.getCell(r, 1).value = k; ws.mergeCells(r, 1, r, 2);
    ws.getCell(r, 3).value = v; ws.getCell(r, 4).value = Number(kode);
    for (let c = 1; c <= 4; c++) { ws.getCell(r, c).border = tipis; ws.getCell(r, c).font = { size: 9 }; ws.getCell(r, c).alignment = tengah; }
  });
  [["Tahun", tahun], ["Bulan", bulan], ["Data", "Komulatif"]].forEach(([k, v], i) => {
    const r = 4 + i;
    ws.getCell(r, 13).value = k as string; ws.getCell(r, 14).value = v as any;
    for (const c of [13, 14]) { ws.getCell(r, c).border = tipis; ws.getCell(r, c).font = { size: 9 }; ws.getCell(r, c).alignment = tengah; }
  });

  const head = ["No", "Kode", "Nama", "Satuan\nLuas", "Satuan\nProduksi", "Luas tan\nakhir\nbulan lalu", "Luas panen\nhabis", "Luas panen\nbelum habis", "Luas rusak", "Luas tambah\ntanam", "Luas tan\nakhir", "Produksi\nHabis", "Produksi\nbelum habis", "Harga Jual\nRp/Kg"];
  head.forEach((h, i) => {
    const c = ws.getCell(8, i + 1); c.value = h; c.font = { bold: true, size: 9 }; c.alignment = tengah; c.border = tipis;
    c.fill = { type: "pattern", pattern: "solid", fgColor: { argb: "FFE2E8F0" } };
    const n = ws.getCell(9, i + 1); n.value = i + 1; n.font = { italic: true, size: 8 }; n.alignment = tengah; n.border = tipis;
  });
  ws.getRow(8).height = 48;

  const idx = idxFrom(tahun, bulan);
  DAFTAR_RSPH.forEach((k, i) => {
    const e: any = riwayat.find((x) => cocok(x.komoditas, k.nama) && idxFrom(x.tahun, x.bulan) === idx);
    const awal = e ? Number(e.luasTanamAwal ?? 0) : 0;
    const v = [
      i + 1, k.kode, k.nama, k.satuan, "Kuintal",
      awal, e?.luasPanenHabis ?? 0, e?.luasPanenBelumHabis ?? 0, e?.luasRusak ?? 0, e?.luasTambahTanam ?? 0,
      null, e?.produksiHabisKw ?? 0, e?.produksiBelumHabisKw ?? 0, e?.hargaJual ?? 0,
    ];
    const r = 10 + i;
    v.forEach((val, ci) => {
      const c = ws.getCell(r, ci + 1);
      c.value = ci === 10 ? { formula: `MAX(0,F${r}-G${r}-I${r}+J${r})` } : (val as any);
      c.border = tipis; c.font = { size: 9 };
      c.alignment = { vertical: "middle", horizontal: ci === 2 ? "left" : ci >= 5 ? "right" : "center" };
      if (ci >= 5) c.numFmt = "#,##0.##";
    });
  });
  const akhir = 10 + DAFTAR_RSPH.length;
  ws.getCell(akhir + 1, 3).value = "Catatan: komoditas yang belum dicatat petugas ditampilkan 0. Kolom 'Luas tan akhir' dihitung otomatis.";
  ws.getCell(akhir + 1, 3).font = { italic: true, size: 8, color: { argb: "FF64748B" } };
  ws.views = [{ state: "frozen", ySplit: 9 }];
  return Buffer.from(await wb.xlsx.writeBuffer());
}
