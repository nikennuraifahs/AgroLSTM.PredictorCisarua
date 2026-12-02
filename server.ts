import express from "express";
import fs from "fs";
import http from "http";
import path from "path";
import os from "os";
import { execFile } from "child_process";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";
import { parseCsv, loadMethodChoices, forecastAll, forecastCommodity, idxFrom, labelPeriode, periodeUtama, type RiwayatEntry, type ForecastItem, type PrediksiSnapshot } from "./forecastEngine";
import { buildLaporan, type RiwayatPrediksiRow } from "./laporanExcel";
import { buildRekapRSPH, statusRekap, DAFTAR_RSPH } from "./rekapRSPH";

dotenv.config();

const ROOT_DIR = process.cwd();
const PROJECT_DIR_CANDIDATES = [
  ROOT_DIR,
  path.resolve(ROOT_DIR, ".."),
  "/Users/santi/Documents/JOKI/joki-1376/revisi-agropredict-lstm-dashboard",
];
const resolveExistingDir = (...parts: string[]) => {
  for (const base of PROJECT_DIR_CANDIDATES) {
    const candidate = path.join(base, ...parts);
    if (fs.existsSync(candidate)) return candidate;
  }
  return path.join(ROOT_DIR, ...parts);
};
const ARTIFACT_DIR = resolveExistingDir("program_colabs", "artefak_model");
const LEGACY_ARTIFACT_DIR = resolveExistingDir("artefak_model");
const MODEL_FIGURE_WHITELIST = new Set([
  "loss_lstm_revisi.png",
  "loss_training.png",
  "shap_global_importance.png",
  "aktual_vs_prediksi.png",
  "residual_plot.png",
  "shap_per_timestep.png",
]);

const DATASET_TEMPLATES: Record<string, { filename: string; headers: string[]; sample: Array<string | number> }> = {
  production: {
    filename: "template_data_produksi_bulanan.csv",
    headers: [
      "Tahun",
      "Bulan",
      "Kode",
      "Nama Komoditas",
      "Luas Tan Akhir",
      "Luas Panen Habis",
      "Luas Panen Belum Habis",
      "Luas Rusak",
      "Luas Tambah Tanam",
      "Produksi Habis (Kw)",
      "Produksi Belum Habis (Kw)",
      "Harga Jual Petani (Rp/Kg)",
    ],
    sample: [2026, "Juli", "TMT", "Tomat", 15.5, 12.2, 3.3, 0.5, 2.1, 50, 12, 8500],
  },
  weather: {
    filename: "template_data_cuaca_bulanan.csv",
    headers: [
      "Tahun",
      "Bulan",
      "Suhu Maks (°C)",
      "Suhu Min (°C)",
      "Suhu Rata-rata (°C)",
      "Kec. Angin Maks (km/h)",
      "Curah Hujan (mm)",
    ],
    sample: [2026, "Juli", 26.2, 19.8, 22.2, 18.0, 282.1],
  },
  fertilizer: {
    filename: "template_data_pupuk.csv",
    headers: [
      "Jenis_Tanaman",
      "Kategori",
      "Total_Pupuk_Kg",
      "Urea_Kg",
      "ZA_Kg",
      "SP36_Kg",
      "KCl_Kg",
      "NPK_Mutiara_Kg",
    ],
    sample: ["Tomat", "Sayuran", 450, 120, 50, 80, 40, 160],
  },
};

function csvEscape(value: string | number) {
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function readCsvRows(csvPath: string) {
  const raw = fs.readFileSync(csvPath, 'utf-8').trim();
  if (!raw) return [];
  const lines = raw.split(new RegExp('\r?\n'));
  const headers = lines[0].split(',').map((item) => item.trim());
  return lines.slice(1).map((line) => {
    const cols = line.split(',');
    return Object.fromEntries(headers.map((header, index) => [header, cols[index]?.trim() ?? '']));
  });
}

function computeCommodityMetrics(csvPath: string, sourceLabel: string) {
  const rows = readCsvRows(csvPath);
  const grouped = new Map<string, { sum: number; count: number }>();
  for (const row of rows) {
    const split = String(row.split || '').toLowerCase();
    if (split && split !== 'test') continue;
    const name = String(row.Nama || '').trim();
    const actual = Number(row.aktual);
    const prediksi = Number(row.prediksi);
    if (!name || !Number.isFinite(actual) || !Number.isFinite(prediksi) || actual === 0) continue;
    const current = grouped.get(name) || { sum: 0, count: 0 };
    current.sum += Math.abs((actual - prediksi) / actual) * 100;
    current.count += 1;
    grouped.set(name, current);
  }
  return [...grouped.entries()].map(([name, item]) => ({
    name,
    mape: Number((item.sum / item.count).toFixed(2)),
    source: sourceLabel,
  }));
}

const INDO_MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"];

function formatPeriodLabel(period: string) {
  const match = period.match(/^(\d{4})-(\d{2})/);
  if (!match) return period;
  const monthIndex = Number(match[2]) - 1;
  const monthLabel = INDO_MONTHS_SHORT[monthIndex] || match[2];
  return `${monthLabel} ${match[1]}`;
}

function variance(values: number[]) {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  return values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (values.length - 1);
}

function computeReliability(csvPath: string, sourceLabel: string) {
  const rows = readCsvRows(csvPath);

  const calculateCronbachForFilter = (filterFn: (row: any) => boolean) => {
    const filteredRows = rows.filter(filterFn);
    const matrix = new Map<string, Map<string, number>>();
    const periodSet = new Set<string>();

    for (const row of filteredRows) {
      const name = String(row.Nama || "").trim();
      const period = String(row.Periode || "").trim();
      const actual = Number(row.aktual);
      const prediksi = Number(row.prediksi);
      if (!name || !period || !Number.isFinite(actual) || !Number.isFinite(prediksi)) continue;

      let accuracy = 0;
      if (actual === 0) {
        accuracy = prediksi === 0 ? 100 : 0;
      } else {
        accuracy = Math.max(0, Math.min(100, 100 - (Math.abs(actual - prediksi) / actual) * 100));
      }

      if (!matrix.has(name)) matrix.set(name, new Map());
      matrix.get(name)!.set(period, accuracy);
      periodSet.add(period);
    }

    const periods = [...periodSet].sort();
    const names = [...matrix.keys()].filter((name) => periods.every((p) => matrix.get(name)!.has(p)));

    if (names.length < 2 || periods.length < 2) {
      return { alpha: 0, n: names.length, k: periods.length, totalRows: filteredRows.length, items: [] };
    }

    const data = names.map((name) => periods.map((p) => matrix.get(name)!.get(p)!));
    const k = periods.length;
    const n = names.length;

    const itemVariances = periods.map((_, j) => variance(data.map((row) => row[j])));
    const totalScores = data.map((row) => row.reduce((sum, v) => sum + v, 0));
    const totalVariance = variance(totalScores);

    const alpha = (k / (k - 1)) * (1 - itemVariances.reduce((sum, v) => sum + v, 0) / totalVariance);

    const items = periods.map((period, j) => ({
      label: formatPeriodLabel(period),
      score: Number((data.reduce((sum, row) => sum + row[j], 0) / n).toFixed(1)),
    }));

    return {
      alpha: Number(alpha.toFixed(4)),
      n,
      k,
      totalRows: filteredRows.length,
      items,
    };
  };

  const testSplitFn = (row: any) => String(row.split || "").toLowerCase() === "test";
  const testMetrics = calculateCronbachForFilter(testSplitFn);
  const allMetrics = calculateCronbachForFilter(() => true);

  const testRows = rows.filter(testSplitFn);
  const details = testRows.map((row) => {
    const name = String(row.Nama || "").trim();
    const period = String(row.Periode || "").trim();
    const aktual = Number(row.aktual);
    const prediksi = Number(row.prediksi);

    let accuracy = 0;
    if (aktual === 0) {
      accuracy = prediksi === 0 ? 100 : 0;
    } else {
      accuracy = Math.max(0, Math.min(100, 100 - (Math.abs(aktual - prediksi) / aktual) * 100));
    }

    return {
      name,
      period: formatPeriodLabel(period),
      prediksi,
      aktual,
      accuracy: Number(accuracy.toFixed(1)),
      match: accuracy >= 70,
    };
  });

  return {
    source: sourceLabel,
    test: testMetrics,
    all: allMetrics,
    details,
  };
}

function safeParseInsightPayload(text: string) {
  const tryParse = (input: string) => {
    try {
      return JSON.parse(input);
    } catch {
      return null;
    }
  };

  const direct = tryParse(text.trim());
  if (direct) return direct;

  const match = text.match(/\{[\s\S]*\}/);
  if (match) {
    const parsed = tryParse(match[0]);
    if (parsed) return parsed;
  }

  return null;
}

function getPythonBinary() {
  if (process.platform !== "win32") return "python3";
  const pythonPath = path.join(process.env.LOCALAPPDATA || "", "Python", "pythoncore-3.14-64", "python.exe");
  if (fs.existsSync(pythonPath)) return pythonPath;
  return "py";
}

function runDatasetParser(filePath: string, datasetType: string, commodity: string) {
  return new Promise<Record<string, unknown>>((resolve, reject) => {
    execFile(
      getPythonBinary(),
      ["parse_uploaded_dataset.py", filePath, datasetType, commodity],
      { cwd: ROOT_DIR, timeout: 20000 },
      (error, stdout, stderr) => {
        if (error) {
          reject(new Error(stderr || error.message));
          return;
        }
        try {
          resolve(JSON.parse(stdout));
        } catch (parseError) {
          reject(parseError);
        }
      }
    );
  });
}

const FALLBACK_PROVINCES = [
  { id: "32", name: "Jawa Barat" },
  { id: "31", name: "DKI Jakarta" },
  { id: "36", name: "Banten" },
];

const FALLBACK_REGENCIES_BY_PROVINCE: Record<string, Array<{ id: string; name: string }>> = {
  "32": [
    { id: "3217", name: "Kabupaten Bandung Barat" },
    { id: "3273", name: "Kota Bandung" },
    { id: "3204", name: "Kabupaten Bandung" },
    { id: "3277", name: "Kota Cimahi" },
  ],
  "31": [
    { id: "3171", name: "Kota Jakarta Selatan" },
    { id: "3173", name: "Kota Jakarta Pusat" },
    { id: "3174", name: "Kota Jakarta Barat" },
  ],
  "36": [
    { id: "3671", name: "Kota Tangerang" },
    { id: "3674", name: "Kota Tangerang Selatan" },
    { id: "3603", name: "Kabupaten Tangerang" },
  ],
};

const FALLBACK_DISTRICTS_BY_REGENCY: Record<string, Array<{ id: string; name: string }>> = {
  "3217": [
    { id: "3217130", name: "Cisarua" },
    { id: "3217120", name: "Parongpong" },
    { id: "3217110", name: "Lembang" },
    { id: "3217140", name: "Ngamprah" },
    { id: "3217150", name: "Padalarang" },
  ],
  "3273": [
    { id: "3273010", name: "Sukasari" },
    { id: "3273020", name: "Coblong" },
    { id: "3273030", name: "Cidadap" },
  ],
  "3204": [
    { id: "3204010", name: "Ciwidey" },
    { id: "3204020", name: "Rancabali" },
    { id: "3204030", name: "Pasirjambu" },
  ],
  "3277": [
    { id: "3277010", name: "Cimahi Selatan" },
    { id: "3277020", name: "Cimahi Tengah" },
    { id: "3277030", name: "Cimahi Utara" },
  ],
};

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT) || 3000;

  app.use(express.json());

  app.use("/program_colabs/artefak_model", express.static(ARTIFACT_DIR));
  app.use("/artefak_model", express.static(LEGACY_ARTIFACT_DIR));

  app.get("/api/dataset/template/:type", (req, res) => {
    const template = DATASET_TEMPLATES[req.params.type];
    if (!template) {
      res.status(404).json({ error: "Tipe template tidak tersedia." });
      return;
    }
    const csv = [
      template.headers.map(csvEscape).join(","),
      template.sample.map(csvEscape).join(","),
    ].join("\n");
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", `attachment; filename="${template.filename}"`);
    res.send(csv);
  });

  app.post("/api/dataset/preview", express.raw({ type: "application/octet-stream", limit: "10mb" }), async (req, res) => {
    const datasetType = String(req.header("x-dataset-type") || "");
    const fileName = String(req.header("x-file-name") || "upload.xlsx").replace(/[^a-zA-Z0-9._-]/g, "_");
    const commodity = String(req.header("x-commodity-name") || "");
    if (!DATASET_TEMPLATES[datasetType]) {
      res.status(400).json({ error: "Tipe dataset tidak valid." });
      return;
    }
    if (!Buffer.isBuffer(req.body) || req.body.length === 0) {
      res.status(400).json({ error: "File belum terkirim." });
      return;
    }

    const tempPath = path.join(os.tmpdir(), `agro-upload-${Date.now()}-${fileName}`);
    try {
      fs.writeFileSync(tempPath, req.body);
      const result = await runDatasetParser(tempPath, datasetType, commodity);
      res.json({ ...result, fileName });
    } catch (error) {
      console.error("Dataset preview failed:", error);
      res.status(400).json({
        error: "File belum bisa diproses. Pastikan format kolom sesuai template dan file tidak rusak.",
      });
    } finally {
      fs.rm(tempPath, { force: true }, () => {});
    }
  });

  app.get("/api/artifacts/:file", (req, res) => {
    const file = req.params.file;
    if (!MODEL_FIGURE_WHITELIST.has(file)) {
      res.status(404).json({ error: "File artefak tidak tersedia." });
      return;
    }

    const candidates = [path.join(ARTIFACT_DIR, file), path.join(LEGACY_ARTIFACT_DIR, file)];
    const fullPath = candidates.find((p) => fs.existsSync(p));
    if (!fullPath) {
      res.status(404).json({ error: "Artefak belum ditemukan di server." });
      return;
    }

    res.sendFile(fullPath);
  });

  app.get("/api/model/evaluation", (_req, res) => {
    try {
      const csvCandidates = [
        path.join(ARTIFACT_DIR, "tabel_evaluasi_final.csv"),
        path.join(LEGACY_ARTIFACT_DIR, "tabel_evaluasi_final.csv"),
      ];
      const csvPath = csvCandidates.find((p) => fs.existsSync(p));
      if (!csvPath) {
        throw new Error("tabel_evaluasi_final.csv not found");
      }

      const lines = fs.readFileSync(csvPath, "utf-8").trim().split(new RegExp("\\r?\\n"));
      const headers = lines[0].split(",").map((item) => item.trim());
      const rows = lines.slice(1).map((line) => {
        const cols = line.split(",");
        return Object.fromEntries(headers.map((header, index) => [header, cols[index]?.trim() ?? ""]));
      });
      const test = rows.find((row) => String(row.split || "").toLowerCase() === "test") || rows[rows.length - 1];

      res.json({
        source: "program_colabs/artefak_model/tabel_evaluasi_final.csv",
        split: test.split || "Test",
        mape: Number(Number(test["MAPE(%)"]).toFixed(2)),
        rmse: Number(Number(test["RMSE(kg)"]).toFixed(2)),
        r2: Number(Number(test.R2).toFixed(3)),
        rows: rows.map((row) => ({
          split: row.split,
          mape: Number(Number(row["MAPE(%)"]).toFixed(2)),
          rmse: Number(Number(row["RMSE(kg)"]).toFixed(2)),
          r2: Number(Number(row.R2).toFixed(3)),
        })),
      });
    } catch (error) {
      console.warn("Evaluation file read failed:", error);
      res.json({
        source: "Fallback statis constants.ts",
        split: "Test",
        mape: 4.2,
        rmse: 120.4,
        r2: 0.96,
        rows: [],
      });
    }
  });

  app.get("/api/model/commodity-metrics", (_req, res) => {
    try {
      const sourcePriority = [
        { file: path.join(ARTIFACT_DIR, "hasil_prediksi_test.csv"), label: "program_colabs/artefak_model/hasil_prediksi_test.csv" },
        { file: path.join(ARTIFACT_DIR, "hasil_prediksi_ensemble_revisi.csv"), label: "program_colabs/artefak_model/hasil_prediksi_ensemble_revisi.csv" },
        { file: path.join(ARTIFACT_DIR, "hasil_prediksi_lstm_revisi.csv"), label: "program_colabs/artefak_model/hasil_prediksi_lstm_revisi.csv" },
      ];
      const availableSources = sourcePriority.filter((item) => fs.existsSync(item.file));
      if (!availableSources.length) {
        throw new Error("hasil_prediksi_*.csv not found");
      }

      const seen = new Map<string, { name: string; mape: number; source: string }>();
      for (const src of availableSources) {
        for (const item of computeCommodityMetrics(src.file, src.label)) {
          if (!seen.has(item.name)) seen.set(item.name, item);
        }
      }

      res.json({
        source: availableSources.map((item) => item.label).join(' + '),
        items: [...seen.values()].sort((a, b) => a.name.localeCompare(b.name, 'id')),
      });
    } catch (error) {
      console.warn("Commodity metrics read failed:", error);
      res.json({ source: "Fallback statis constants.ts", artifactDir: ARTIFACT_DIR, items: [] });
    }
  });

  app.get("/api/model/reliability", (_req, res) => {
    try {
      const csvCandidates = [
        { file: path.join(ARTIFACT_DIR, "hasil_prediksi_test.csv"), label: "program_colabs/artefak_model/hasil_prediksi_test.csv" },
        { file: path.join(LEGACY_ARTIFACT_DIR, "hasil_prediksi_test.csv"), label: "artefak_model/hasil_prediksi_test.csv" },
      ];
      const source = csvCandidates.find((item) => fs.existsSync(item.file));
      if (!source) {
        throw new Error("hasil_prediksi_test.csv not found");
      }

      res.json(computeReliability(source.file, source.label));
    } catch (error) {
      console.warn("Reliability computation failed:", error);
      res.json({
        source: "Fallback statis (data uji tidak tersedia)",
        test: {
          alpha: 0.8902,
          n: 9,
          k: 6,
          totalRows: 54,
          items: [
            { label: "Okt 2025", score: 75.8 },
            { label: "Nov 2025", score: 74.3 },
            { label: "Des 2025", score: 78.5 },
            { label: "Jan 2026", score: 54.5 },
            { label: "Feb 2026", score: 47.9 },
            { label: "Mar 2026", score: 72.6 }
          ]
        },
        all: {
          alpha: 0.9585,
          n: 9,
          k: 36,
          totalRows: 324
        },
        details: [
          { name: "Bawang Daun", period: "Okt 2025", prediksi: 16000, aktual: 14500, accuracy: 90.3, match: true },
          { name: "Bawang Daun", period: "Nov 2025", prediksi: 14500, aktual: 37500, accuracy: 38.7, match: false },
          { name: "Bawang Daun", period: "Des 2025", prediksi: 37500, aktual: 24000, accuracy: 43.8, match: false },
          { name: "Bawang Daun", period: "Jan 2026", prediksi: 24000, aktual: 60000, accuracy: 40.0, match: false },
          { name: "Bawang Daun", period: "Feb 2026", prediksi: 60000, aktual: 60000, accuracy: 100.0, match: true },
          { name: "Bawang Daun", period: "Mar 2026", prediksi: 60000, aktual: 60000, accuracy: 100.0, match: true }
        ]
      });
    }
  });

  // Gemini API setup (lazy-initialized only when GEMINI_API_KEY is configured)
  const geminiApiKey = process.env.GEMINI_API_KEY?.trim() || "";
  const ai = geminiApiKey
    ? new GoogleGenAI({
        apiKey: geminiApiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      })
    : null;

  // API Routes
  app.post("/api/ai/insights", async (req, res) => {
    try {
      const { predictionData, evaluationMetrics, commodityName } = req.body;
      
      const prompt = `
        Sebagai pakar data science pertanian di Kabupaten Bandung Barat, berikan output HANYA JSON valid untuk prediksi komoditas hortikultura berikut:
        - Komoditas: ${commodityName || 'Tanaman Sayuran/Buah'}
        - Prediksi Produksi Bulan Berikutnya: ${predictionData.value} kg
        - Status Tren: ${predictionData.status}
        - Akurasi Model LSTM (MAPE): ${evaluationMetrics.mape}%
        - R-Square: ${evaluationMetrics.r2}
        
        Format JSON wajib:
        {
          "insights": "teks analisis singkat dengan bullet markdown",
          "factors": [
            { "label": "string", "value": "string atau number", "unit": "string", "note": "string" }
          ]
        }
        
        Isi factors minimal 4 item dan fokus pada faktor yang benar-benar memengaruhi hasil: luas panen efektif, dosis pupuk, suhu rata-rata, curah hujan, angin maksimum, atau faktor relevan lain.
        Gunakan bahasa Indonesia yang profesional, ringkas, dan memotivasi akademis/praktis.
      `;

      let insightsText = "";
      let factors: Array<{ label: string; value: string | number; unit?: string; note: string }> = [];

      if (ai) {
        try {
          const result = await ai.models.generateContent({
            model: "gemini-2.5-flash",
            contents: prompt,
          });
          const parsed = result.text ? safeParseInsightPayload(result.text) : null;
          if (parsed?.insights) {
            insightsText = String(parsed.insights);
            if (Array.isArray(parsed.factors)) {
              factors = parsed.factors
                .filter((item: any) => item && item.label && item.note)
                .slice(0, 5)
                .map((item: any) => ({
                  label: String(item.label),
                  value: item.value ?? '',
                  unit: item.unit ? String(item.unit) : '',
                  note: String(item.note),
                }));
            }
          } else {
            insightsText = result.text || "";
          }
        } catch (geminiError) {
          console.warn("Gemini API call failed, using high-quality local fallback:", geminiError);
        }
      }

      // If Gemini was skipped, failed, or returned empty, generate a gorgeous localized professional fallback
      if (!insightsText) {
        const trendText = predictionData.status === "Meningkat" ? "peningkatan" : "penurunan";
        insightsText = `**Analisis Prediktif Hortikultura Kecamatan Cisarua:**\n\n` +
          `* **Manajemen Nutrisi & Tanah**: Berdasarkan prediksi LSTM yang menunjukkan tren **${trendText}** sebesar **${predictionData.value.toLocaleString('id-ID')} kg**, direkomendasikan aplikasi pupuk hara makro secara presisi guna memperkuat kesuburan tanah pegunungan.\n` +
          `* **Intervensi Iklim Mikro**: Manfaatkan temperatur rata-rata kawasan Cisarua yang sejuk untuk meminimalkan deviasi hasil rill dengan merujuk pada standar eror model (MAPE ${evaluationMetrics.mape}%).\n` +
          `* **Optimalisasi Lahan Efektif**: Atur rotasi tanam secara berkala guna mempertahankan daya dukung lahan dan stabilitas nilai R-Square (${evaluationMetrics.r2}) model prediksi.`;
        factors = [
          {
            label: "Luas Panen Efektif",
            value: predictionData.value,
            unit: "kg",
            note: "Menjadi dasar utama estimasi hasil bulan berikutnya.",
          },
          {
            label: "Dosis Pupuk",
            value: predictionData.pupuk,
            unit: "kg",
            note: "Pengaturan pupuk yang presisi menjaga stabilitas hasil.",
          },
          {
            label: "Suhu Rata-rata",
            value: predictionData.suhuAvg,
            unit: "°C",
            note: "Iklim sejuk Cisarua ikut membentuk performa model.",
          },
          {
            label: "Curah Hujan",
            value: predictionData.curahHujan ?? 0,
            unit: "mm",
            note: "Dibaca dari Open-Meteo saat prediksi dijalankan.",
          },
        ];
      }

      if (!factors.length) {
        factors = [
          {
            label: "Luas Panen Efektif",
            value: predictionData.value,
            unit: "kg",
            note: "Menjadi dasar utama estimasi hasil bulan berikutnya.",
          },
          {
            label: "Dosis Pupuk",
            value: predictionData.pupuk,
            unit: "kg",
            note: "Pengaturan pupuk yang presisi menjaga stabilitas hasil.",
          },
          {
            label: "Suhu Rata-rata",
            value: predictionData.suhuAvg,
            unit: "°C",
            note: "Iklim sejuk Cisarua ikut membentuk performa model.",
          },
          {
            label: "Curah Hujan",
            value: predictionData.curahHujan ?? 0,
            unit: "mm",
            note: "Dibaca dari Open-Meteo saat prediksi dijalankan.",
          },
        ];
      }

      res.json({ insights: insightsText, factors });
    } catch (error) {
      console.error("General API Error:", error);
      // Return a safe fallback instead of throwing 500
      try {
        const { predictionData, evaluationMetrics } = req.body;
        const trendText = predictionData?.status === "Meningkat" ? "peningkatan" : "penurunan";
        const val = predictionData?.value ? predictionData.value.toLocaleString('id-ID') : "0";
        const mape = evaluationMetrics?.mape || "5.0";
        res.json({
          insights: `**Analisis Prediktif Hortikultura Kecamatan Cisarua:**\n\n` +
            `* **Manajemen Nutrisi & Tanah**: Berdasarkan estimasi model LSTM yang menunjukkan tren **${trendText}** (${val} kg), direkomendasikan penyelarasan hara makro pada tanah.\n` +
            `* **Adaptasi Iklim Mikro**: Sesuaikan pola tanam pegunungan Bandung Barat dengan tingkat akurasi historis model (MAPE ${mape}%).\n` +
            `* **Tata Kelola Panen**: Lakukan pencatatan berkelanjutan untuk meningkatkan keandalan sistem kecerdasan buatan.`,
          factors: []
        });
      } catch (innerErr) {
        res.json({
          insights: `**Analisis Prediktif Hortikultura Kecamatan Cisarua:**\n\n` +
            `* **Rekomendasi Berbasis Model**: Optimalkan penggunaan input hara tanah (pupuk) dan pantau kestabilan debit air.\n` +
            `* **Mitigasi Deviasi**: Terapkan metode penanaman modern seperti rumah kaca atau mulsa plastik untuk menekan galat produksi.`,
          factors: []
        });
      }
    }
  });

  app.get("/api/weather/forecast", async (req, res) => {
    const latitude = Number(req.query.latitude ?? -6.8159);
    const longitude = Number(req.query.longitude ?? 107.5535);
    const locationName = typeof req.query.location === "string" && req.query.location.trim()
      ? req.query.location.trim()
      : "Titik referensi cuaca Kecamatan Cisarua, Kabupaten Bandung Barat";

    if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
      res.status(400).json({ error: "Latitude dan longitude harus berupa angka." });
      return;
    }
    const url = new URL("https://api.open-meteo.com/v1/forecast");
    url.searchParams.set("latitude", latitude.toString());
    url.searchParams.set("longitude", longitude.toString());
    url.searchParams.set("daily", "temperature_2m_mean,precipitation_sum");
    url.searchParams.set("forecast_days", "16");
    url.searchParams.set("timezone", "Asia/Jakarta");

    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Open-Meteo error: ${response.status}`);
      const data = await response.json() as {
        daily?: {
          time?: string[];
          temperature_2m_mean?: number[];
          precipitation_sum?: number[];
        };
      };

      const dates = data.daily?.time || [];
      const temps = data.daily?.temperature_2m_mean || [];
      const rains = data.daily?.precipitation_sum || [];
      const avg = (values: number[]) => values.length
        ? values.reduce((sum, value) => sum + Number(value || 0), 0) / values.length
        : 0;

      res.json({
        source: "Open-Meteo API",
        location: locationName,
        latitude,
        longitude,
        period: dates.length ? `${dates[0]} s.d. ${dates[dates.length - 1]}` : "Forecast 16 hari",
        temperatureMean: Number(avg(temps).toFixed(1)),
        precipitationSum: Number(rains.reduce((sum, value) => sum + Number(value || 0), 0).toFixed(1)),
        daily: dates.map((date, index) => ({
          date,
          temperature: temps[index],
          precipitation: rains[index],
        })),
      });
    } catch (error) {
      console.warn("Open-Meteo fetch failed, returning local fallback:", error);
      res.json({
        source: "Fallback lokal saat Open-Meteo tidak tersedia",
        location: locationName,
        latitude,
        longitude,
        period: "Estimasi lokal",
        temperatureMean: 22.4,
        precipitationSum: 86.5,
        daily: [],
      });
    }
  });

  app.get("/api/weather/history", async (req, res) => {
    const latitude = Number(req.query.latitude ?? -6.8159);
    const longitude = Number(req.query.longitude ?? 107.5535);
    const yearsParam = typeof req.query.years === "string" && req.query.years.trim()
      ? req.query.years
      : "";
    const years = yearsParam
      ? yearsParam.split(",").map((year) => Number(year.trim())).filter((year) => Number.isFinite(year))
      : [new Date().getFullYear() - 1, new Date().getFullYear()];

    if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
      res.status(400).json({ error: "Latitude dan longitude harus berupa angka." });
      return;
    }

    const today = new Date();
    const todayStr = today.toISOString().slice(0, 10);

    const allRows: Array<Record<string, string | number>> = [];
    try {
      for (const year of years) {
        const isCurrentOrFutureYear = year >= today.getFullYear();
        const endDate = isCurrentOrFutureYear ? todayStr : `${year}-12-31`;
        const startDate = `${year}-01-01`;
        if (isCurrentOrFutureYear && startDate > endDate) continue;

        const url = new URL("https://archive-api.open-meteo.com/v1/archive");
        url.searchParams.set("latitude", latitude.toString());
        url.searchParams.set("longitude", longitude.toString());
        url.searchParams.set("start_date", startDate);
        url.searchParams.set("end_date", endDate);
        url.searchParams.set("daily", "temperature_2m_mean,precipitation_sum,wind_speed_10m_max");
        url.searchParams.set("timezone", "Asia/Jakarta");

        const response = await fetch(url);
        if (!response.ok) throw new Error(`Open-Meteo archive error: ${response.status}`);
        const data = await response.json() as {
          daily?: {
            time?: string[];
            temperature_2m_mean?: number[];
            precipitation_sum?: number[];
            wind_speed_10m_max?: number[];
          };
        };

        const dates = data.daily?.time || [];
        const temps = data.daily?.temperature_2m_mean || [];
        const rains = data.daily?.precipitation_sum || [];
        const winds = data.daily?.wind_speed_10m_max || [];
        dates.forEach((date, index) => {
          allRows.push({
            year,
            date,
            temperature_mean: temps[index] ?? "",
            precipitation_sum: rains[index] ?? "",
            wind_speed_max: winds[index] ?? "",
          });
        });
      }

      const headers = ["year", "date", "temperature_mean", "precipitation_sum", "wind_speed_max"];
      const csv = [
        headers.join(","),
        ...allRows.map((row) => headers.map((header) => csvEscape(row[header] ?? "")).join(",")),
      ].join("\n");

      res.setHeader("Content-Type", "text/csv; charset=utf-8");
      res.setHeader("Content-Disposition", `attachment; filename="open_meteo_history_${years.join("_")}.csv"`);
      res.send(csv);
    } catch (error) {
      console.warn("Open-Meteo history fetch failed:", error);
      res.status(500).json({ error: "History Open-Meteo belum bisa diunduh saat ini." });
    }
  });

  app.get("/api/location/search", async (req, res) => {
    const query = typeof req.query.q === "string" ? req.query.q.trim() : "";
    if (query.length < 3) {
      res.json({ source: "OpenStreetMap Nominatim", rows: [] });
      return;
    }

    const url = new URL("https://nominatim.openstreetmap.org/search");
    url.searchParams.set("q", query);
    url.searchParams.set("format", "jsonv2");
    url.searchParams.set("addressdetails", "1");
    url.searchParams.set("limit", "5");
    url.searchParams.set("countrycodes", "id");
    url.searchParams.set("accept-language", "id");

    try {
      const response = await fetch(url, {
        headers: {
          "User-Agent": "Agro-LSTM-Predictor/1.0 (research dashboard)",
        },
      });
      if (!response.ok) throw new Error(`Nominatim error: ${response.status}`);
      const data = await response.json() as Array<{
        display_name: string;
        lat: string;
        lon: string;
        type?: string;
        category?: string;
      }>;

      res.json({
        source: "OpenStreetMap Nominatim",
        rows: data.map((item) => ({
          name: item.display_name,
          latitude: Number(item.lat),
          longitude: Number(item.lon),
          type: item.type || item.category || "location",
        })),
      });
    } catch (error) {
      console.warn("Location search failed:", error);
      res.json({
        source: "Fallback lokal",
        rows: [
          {
            name: "Titik referensi cuaca Kecamatan Cisarua, Kabupaten Bandung Barat",
            latitude: -6.8159,
            longitude: 107.5535,
            type: "default",
          },
        ],
      });
    }
  });

  app.get("/api/regions/provinces", async (_req, res) => {
    try {
      const response = await fetch("https://wilayah.web.id/api/provinces?limit=100");
      if (!response.ok) throw new Error(`Region API error: ${response.status}`);
      const payload = await response.json() as { data?: Array<{ code: string; name: string }> };
      const rows = (payload.data || []).map((item) => ({ id: item.code, name: item.name }));
      res.json({
        source: "wilayah.web.id",
        rows: rows.length ? rows : FALLBACK_PROVINCES,
      });
    } catch (error) {
      console.warn("Province fetch failed:", error);
      res.json({
        source: "Fallback lokal",
        rows: FALLBACK_PROVINCES,
      });
    }
  });

  app.get("/api/regions/regencies/:provinceId", async (req, res) => {
    try {
      const response = await fetch(`https://wilayah.web.id/api/regencies/${req.params.provinceId}?limit=100`);
      if (!response.ok) throw new Error(`Region API error: ${response.status}`);
      const payload = await response.json() as { data?: Array<{ code: string; name: string }> };
      const fallbackRows = FALLBACK_REGENCIES_BY_PROVINCE[req.params.provinceId] || FALLBACK_REGENCIES_BY_PROVINCE["32"];
      const rows = (payload.data || []).map((item) => ({ id: item.code, name: item.name }));
      res.json({
        source: "wilayah.web.id",
        rows: rows.length ? rows : fallbackRows,
      });
    } catch (error) {
      console.warn("Regency fetch failed:", error);
      res.json({
        source: "Fallback lokal",
        rows: FALLBACK_REGENCIES_BY_PROVINCE[req.params.provinceId] || FALLBACK_REGENCIES_BY_PROVINCE["32"],
      });
    }
  });

  app.get("/api/regions/districts/:regencyId", async (req, res) => {
    try {
      const response = await fetch(`https://wilayah.web.id/api/districts/${req.params.regencyId}?limit=100`);
      if (!response.ok) throw new Error(`Region API error: ${response.status}`);
      const payload = await response.json() as { data?: Array<{ code: string; name: string }> };
      const fallbackRows = FALLBACK_DISTRICTS_BY_REGENCY[req.params.regencyId] || FALLBACK_DISTRICTS_BY_REGENCY["3217"];
      const rows = (payload.data || []).map((item) => ({ id: item.code, name: item.name }));
      res.json({
        source: "wilayah.web.id",
        rows: rows.length ? rows : fallbackRows,
      });
    } catch (error) {
      console.warn("District fetch failed:", error);
      res.json({
        source: "Fallback lokal",
        rows: FALLBACK_DISTRICTS_BY_REGENCY[req.params.regencyId] || FALLBACK_DISTRICTS_BY_REGENCY["3217"],
      });
    }
  });

  app.get("/api/shap/feature-importance", (_req, res) => {
    try {
      const csvCandidates = [
        path.join(process.cwd(), "program_colabs", "artefak_model", "shap_feature_importance.csv"),
        path.join(process.cwd(), "artefak_model", "shap_feature_importance.csv"),
      ];
      const csvPath = csvCandidates.find((p) => fs.existsSync(p));
      if (!csvPath) {
        throw new Error("shap_feature_importance.csv not found");
      }
      const rows = fs.readFileSync(csvPath, "utf-8")
        .trim()
        .split(/\r?\n/)
        .slice(1)
        .map((line) => {
          const [feature, importance] = line.split(",");
          return {
            feature,
            label: feature
              .replace(/_/g, " ")
              .replace("kg", "kg")
              .replace(/\b\w/g, (char) => char.toUpperCase()),
            importance: Number(importance),
          };
        })
        .filter((row) => row.feature && Number.isFinite(row.importance))
        .sort((a, b) => b.importance - a.importance);

      res.json({
        source: "SHAP feature importance hasil notebook penelitian",
        rows,
      });
    } catch (error) {
      console.warn("SHAP file read failed:", error);
      res.json({
        source: "Fallback lokal",
        rows: [
          { feature: "Suhu_Rata", label: "Suhu Rata", importance: 0.0409 },
          { feature: "bulan_cos", label: "Bulan Cos", importance: 0.0253 },
          { feature: "Luas_Panen_ha", label: "Luas Panen Ha", importance: 0.0239 },
        ],
      });
    }
  });


  // ===== BPP: riwayat input bulanan + prakiraan bulan depan =====
  const DATA_DIR = path.join(ROOT_DIR, "data");
  const RIWAYAT_FILE = path.join(DATA_DIR, "riwayat_bpp.json");
  const FINAL_CSV = path.join(ARTIFACT_DIR, "data_produksi_final.csv");
  const ENSEMBLE_CFG = path.join(ARTIFACT_DIR, "konfigurasi_ensemble_revisi.json");
  const readRiwayat = (): RiwayatEntry[] => {
    try {
      return JSON.parse(fs.readFileSync(RIWAYAT_FILE, "utf8"));
    } catch {
      return [];
    }
  };
  const writeRiwayat = (items: RiwayatEntry[]) => {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    const tmp = RIWAYAT_FILE + ".tmp";
    fs.writeFileSync(tmp, JSON.stringify(items, null, 2), "utf8");
    fs.renameSync(tmp, RIWAYAT_FILE);
  };
  const LAPORAN_DIR = path.join(ROOT_DIR, "laporan");
  const loadBase = () => ({ rows: parseCsv(FINAL_CSV), choices: loadMethodChoices(ENSEMBLE_CFG) });

  // ----- Riwayat prediksi otomatis (satu catatan per komoditas per bulan) -----
  const SNAP_FILE = path.join(DATA_DIR, "riwayat_prediksi.json");
  const readSnaps = (): PrediksiSnapshot[] => {
    try {
      return JSON.parse(fs.readFileSync(SNAP_FILE, "utf8"));
    } catch {
      return [];
    }
  };
  const writeSnaps = (items: PrediksiSnapshot[]) => {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    const tmp = SNAP_FILE + ".tmp";
    fs.writeFileSync(tmp, JSON.stringify(items, null, 2), "utf8");
    fs.renameSync(tmp, SNAP_FILE);
  };
  // Hanya komoditas yang lolos uji model, atau yang pernah diisi petugas BPP.
  const eligible = (f: ForecastItem, riwayat: RiwayatEntry[]) =>
    f.arah !== "tidak_andal" &&
    (f.keandalan === "model teruji" || riwayat.some((e) => e.komoditas.toLowerCase() === f.komoditas.toLowerCase()));
  const upsertSnaps = (items: ForecastItem[], riwayat: RiwayatEntry[]) => {
    const snaps = readSnaps();
    const now = new Date().toISOString();
    let changed = false;
    for (const f of items) {
      if (!eligible(f, riwayat)) continue;
      const id = `${f.komoditas}|${f.targetIdx}`.toLowerCase();
      const ex = snaps.find((s) => s.id === id);
      if (!ex) {
        snaps.push({ id, komoditas: f.komoditas, periodeIdx: f.targetIdx, periode: f.periodeTarget, prediksiKg: f.prediksiKg, arah: f.arah, perubahanPct: f.perubahanPct, metodeLabel: f.metodeLabel, dibuat: now, diperbarui: now });
        changed = true;
      } else if (ex.prediksiKg !== f.prediksiKg) {
        Object.assign(ex, { prediksiKg: f.prediksiKg, arah: f.arah, perubahanPct: f.perubahanPct, metodeLabel: f.metodeLabel, diperbarui: now });
        changed = true;
      }
    }
    if (changed) writeSnaps(snaps);
  };
  const joinSnaps = (riwayat: RiwayatEntry[]): RiwayatPrediksiRow[] =>
    readSnaps().map((s) => {
      const e = riwayat.find((r) => r.komoditas.toLowerCase() === s.komoditas.toLowerCase() && idxFrom(r.tahun, r.bulan) === s.periodeIdx);
      const aktual = e ? e.produksiKg : null;
      const selisih = aktual && aktual > 0 ? Math.round(((s.prediksiKg - aktual) / aktual) * 1000) / 10 : null;
      let status = "Menunggu data bulan ini";
      if (aktual !== null) status = selisih !== null && Math.abs(selisih) <= 20 ? "Cukup mendekati (selisih 20% atau kurang)" : "Meleset cukup jauh";
      return { periode: s.periode, periodeIdx: s.periodeIdx, komoditas: s.komoditas, prediksiKg: s.prediksiKg, aktualKg: aktual, selisihPct: selisih, status, dicatat: new Date(s.diperbarui).toLocaleString("id-ID", { dateStyle: "medium", timeStyle: "short" }) };
    });

  // ----- Arsip laporan Excel otomatis (satu file per bulan perkiraan, folder laporan/) -----
  const buatLaporan = async () => {
    const { rows, choices } = loadBase();
    const riw = readRiwayat();
    const forecast = forecastAll(rows, riw, choices);
    upsertSnaps(forecast, riw);
    const buf = await buildLaporan({ forecast, riwayatPrediksi: joinSnaps(riw), riwayat: riw, dataDasar: rows });
    const nama = `Laporan_Prakiraan_BPP_${periodeUtama(forecast).replace(/\s+/g, "_")}.xlsx`;
    return { buf, nama };
  };
  const simpanArsip = async (hanyaJikaBelumAda = false) => {
    try {
      const { buf, nama } = await buatLaporan();
      const file = path.join(LAPORAN_DIR, nama);
      if (hanyaJikaBelumAda && fs.existsSync(file)) return;
      fs.mkdirSync(LAPORAN_DIR, { recursive: true });
      fs.writeFileSync(file + ".tmp", buf);
      fs.renameSync(file + ".tmp", file);
    } catch (e) {
      console.error("Gagal menyimpan arsip laporan:", e);
    }
  };

  app.get("/api/bpp/arsip", (_req, res) => {
    try {
      const items = fs.existsSync(LAPORAN_DIR)
        ? fs.readdirSync(LAPORAN_DIR).filter((n) => n.startsWith("Laporan_") && n.endsWith(".xlsx")).map((n) => {
            const st = fs.statSync(path.join(LAPORAN_DIR, n));
            return { nama: n, ukuranKB: Math.max(1, Math.round(st.size / 1024)), diubah: st.mtime.toISOString() };
          }).sort((a, b) => b.diubah.localeCompare(a.diubah))
        : [];
      res.json({ items });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "Gagal membaca arsip" });
    }
  });

  app.get("/api/bpp/arsip/:nama", (req, res) => {
    const nama = path.basename(req.params.nama);
    const file = path.join(LAPORAN_DIR, nama);
    if (!nama.startsWith("Laporan_") || !nama.endsWith(".xlsx") || !fs.existsSync(file)) {
      return res.status(404).json({ error: "File arsip tidak ditemukan" });
    }
    res.download(file, nama);
  });

  app.get("/api/bpp/forecast", (_req, res) => {
    try {
      const { rows, choices } = loadBase();
      const riw = readRiwayat();
      const items = forecastAll(rows, riw, choices);
      upsertSnaps(items, riw);
      void simpanArsip(true); // arsip bulan ini dibuat otomatis bila belum ada
      res.json({ periodeTarget: periodeUtama(items) || null, items });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "Gagal menghitung prakiraan" });
    }
  });

  app.get("/api/bpp/riwayat", (_req, res) => {
    const items = readRiwayat().sort((a, b) => b.dibuat.localeCompare(a.dibuat));
    res.json({ items });
  });

  app.post("/api/bpp/riwayat", async (req, res) => {
    try {
      const b = req.body || {};
      const tahun = Number(b.tahun);
      const komoditas = String(b.commodityName || b.komoditas || "").trim();
      const bulan = String(b.bulan || "").trim();
      if (!komoditas || !bulan || !Number.isFinite(tahun)) {
        return res.status(400).json({ error: "Komoditas, tahun, dan bulan wajib diisi." });
      }
      const num = (v: any) => (Number.isFinite(Number(v)) ? Number(v) : 0);
      const produksiKg = Math.round((num(b.produksiHabisKw) + num(b.produksiBelumHabisKw)) * 100);
      const { rows, choices } = loadBase();
      const all = readRiwayat();
      const idx = idxFrom(tahun, bulan);
      // Prakiraan yang dibuat SEBELUM data bulan ini masuk (untuk dibandingkan dengan kenyataan).
      const before = all.filter((e) => !(e.komoditas.toLowerCase() === komoditas.toLowerCase() && idxFrom(e.tahun, e.bulan) >= idx));
      const f = forecastCommodity(komoditas, rows, before, choices, idx);
      const prev = f && f.tigaBulan[2].kg !== null ? f.prediksiKg : null;
      const entry: RiwayatEntry = {
        id: `${komoditas}-${tahun}-${bulan}`.toLowerCase().replace(/[^a-z0-9]+/g, "-"),
        komoditas, tahun, bulan,
        luasPanenHabis: num(b.luasPanenHabis), luasPanenBelumHabis: num(b.luasPanenBelumHabis),
        produksiHabisKw: num(b.produksiHabisKw), produksiBelumHabisKw: num(b.produksiBelumHabisKw),
        luasRusak: num(b.luasRusak), luasTanamAwal: num(b.luasTanamAwal), luasTambahTanam: num(b.luasTambahTanam), pupuk: num(b.pupuk), hargaJual: num(b.hargaJual),
        produksiKg,
        prediksiSebelumnya: prev,
        selisihPct: prev !== null && produksiKg > 0 ? Math.round(((prev - produksiKg) / produksiKg) * 1000) / 10 : null,
        dibuat: new Date().toISOString(),
      };
      const keepNote = all.find((e) => e.id === entry.id)?.catatan;
      if (b.catatan || keepNote) entry.catatan = String(b.catatan ?? keepNote ?? "");
      if (f) upsertSnaps([f], [entry, ...all]);
      writeRiwayat([entry, ...all.filter((e) => e.id !== entry.id)]);
      await simpanArsip();
      res.json({ ok: true, entry });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "Gagal menyimpan riwayat" });
    }
  });

  app.patch("/api/bpp/riwayat/:id", (req, res) => {
    const all = readRiwayat();
    const e = all.find((x) => x.id === req.params.id);
    if (!e) return res.status(404).json({ error: "Catatan tidak ditemukan" });
    e.catatan = String(req.body?.catatan ?? "").slice(0, 500);
    writeRiwayat(all);
    void simpanArsip();
    res.json({ ok: true });
  });

  app.get("/api/bpp/prediksi-riwayat", (_req, res) => {
    res.json({ items: joinSnaps(readRiwayat()).sort((a, b) => b.periodeIdx - a.periodeIdx || a.komoditas.localeCompare(b.komoditas)) });
  });

  app.get("/api/bpp/rekap/status", (req, res) => {
    const tahun = Number(req.query.tahun), bulan = String(req.query.bulan || "");
    res.json({ ...statusRekap(readRiwayat(), tahun, bulan), daftar: DAFTAR_RSPH.map((k) => k.nama) });
  });

  app.get("/api/bpp/rekap.xlsx", async (req, res) => {
    try {
      const tahun = Number(req.query.tahun), bulan = String(req.query.bulan || "");
      if (!Number.isFinite(tahun) || !bulan) return res.status(400).json({ error: "Tahun dan bulan wajib diisi." });
      const buf = await buildRekapRSPH(readRiwayat(), tahun, bulan);
      res.setHeader("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
      res.setHeader("Content-Disposition", `attachment; filename="RSPH-SBS_Cisarua_${bulan}_${tahun}.xlsx"`);
      res.send(buf);
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "Gagal membuat rekap" });
    }
  });

  app.get("/api/bpp/laporan.xlsx", async (_req, res) => {
    try {
      const { buf, nama } = await buatLaporan();
      res.setHeader("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
      res.setHeader("Content-Disposition", `attachment; filename="${nama}"`);
      res.send(buf);
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "Gagal membuat laporan" });
    }
  });

  app.delete("/api/bpp/riwayat/:id", (req, res) => {
    writeRiwayat(readRiwayat().filter((e) => e.id !== req.params.id));
    void simpanArsip();
    res.json({ ok: true });
  });

  app.get("/api/bpp/riwayat.csv", (_req, res) => {
    const head = ["Tahun","Bulan","Komoditas","Luas panen habis (ha)","Luas panen belum habis (ha)","Produksi habis (kw)","Produksi belum habis (kw)","Luas rusak (ha)","Pupuk (kg)","Harga jual (Rp/kg)","Produksi (kg)","Prakiraan sebelumnya (kg)","Selisih (%)","Dicatat"];
    const lines = readRiwayat().map((e) => [e.tahun,e.bulan,e.komoditas,e.luasPanenHabis,e.luasPanenBelumHabis,e.produksiHabisKw,e.produksiBelumHabisKw,e.luasRusak,e.pupuk,e.hargaJual,e.produksiKg,e.prediksiSebelumnya ?? "",e.selisihPct ?? "",e.dibuat].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","));
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="riwayat_bpp.csv"');
    res.send("\ufeff" + [head.join(","), ...lines].join("\n"));
  });

  app.use("/program_colabs", express.static(path.join(ROOT_DIR, "program_colabs")));
  app.use("/artefak_model", express.static(path.join(ROOT_DIR, "artefak_model")));

  const httpServer = http.createServer(app);

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR === "true" ? false : { server: httpServer },
      },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  const listenWithFallback = (port: number, remainingAttempts = 10) => {
    const onListening = () => {
      httpServer.off("error", onError);
      console.log(`Server running on http://localhost:${port}`);
    };

    const onError = (err: NodeJS.ErrnoException) => {
      httpServer.off("listening", onListening);
      if ((err.code === "EADDRINUSE" || err.code === "EACCES") && remainingAttempts > 0) {
        console.warn(`Port ${port} tidak tersedia (${err.code}), mencoba port ${port + 1}...`);
        listenWithFallback(port + 1, remainingAttempts - 1);
        return;
      }
      throw err;
    };

    httpServer.once("error", onError);
    httpServer.once("listening", onListening);
    httpServer.listen(port, "0.0.0.0");
  };

  listenWithFallback(PORT);
}

startServer();
