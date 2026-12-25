import { useEffect, useState } from "react";
import { ArrowRight, FileSearch, FlaskConical } from "lucide-react";
import { MODEL_NAMES } from "./modelNames.js";
import { explain, getChallenge } from "./api.js";
import LimeResult from "./components/LimeResult.jsx";
import ExperimentResults from "./components/ExperimentResults.jsx";
import Occlusion from "./components/Occlusion.jsx";

const label = (value) => value === 1 ? "Tin thật" : "Tin giả";
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 2 });

export default function App() {
  const [text, setText] = useState("");
  const [catalog, setCatalog] = useState(null);
  const [sample, setSample] = useState(null);
  const [result, setResult] = useState(null);

  const [useGemini, setUseGemini] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [dashboard, setDashboard] = useState(false);

  useEffect(() => {
    getChallenge().then(setCatalog).catch(() => setCatalog(null));
  }, []);

  function reset() {
    setResult(null);
    setError("");
  }

  function edit(value, example = null) {
    setText(value);
    setSample(example);
    reset();
  }

  async function analyze(event) {
    event.preventDefault();
    if (!text.trim() || busy) return;
    reset();
    setBusy("explain");
    try {
      const report = await explain({ text, version: "expanded_104", model: "M5",
        useGemini, readerMode: true, numSamples: 500 });
      if (report.model !== "M5" || report.filter_version !== "expanded_104") {
        throw new Error("Máy chủ trả về sai phiên bản mô hình.");
      }
      setResult(report);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }

  const examples = ["PD-02-F", "PH-01-R", "TM-04-R"].map(id =>
    catalog?.cases.find(item => item.id === id)).filter(Boolean);

  return (
    <div className="min-h-screen bg-[#f4f7f6] text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-5 py-4">
          <span className="flex items-center gap-2 font-bold"><FileSearch size={22} className="text-teal-700" /> {MODEL_NAMES.M5}</span>
          <button className="btn btn-secondary" onClick={() => setDashboard(v => !v)}>
            <FlaskConical size={16} /> {dashboard ? "Quay lại phân tích" : "Kết quả thực nghiệm"}
          </button>
        </div>
      </header>
      <main className="mx-auto max-w-5xl px-5 py-8 sm:py-12">
        {dashboard ? <ExperimentResults /> : <>
          <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Phân tích tin y tế</h1>
          <p className="mt-2 text-slate-600">Nhập nội dung tiếng Việt để xem dự đoán và những cụm từ ảnh hưởng đến kết quả.</p>
          <form onSubmit={analyze} className="mt-6 space-y-4 rounded-2xl border border-slate-200 bg-white p-5 sm:p-6">
            <label htmlFor="news" className="block font-semibold">Văn bản cần phân tích</label>
            <textarea id="news" className="input w-full resize-y" rows={5} value={text} disabled={!!busy}
              onChange={e => edit(e.target.value)} placeholder="Dán hoặc nhập một câu tại đây…" />
            {!!examples.length && <div className="flex flex-wrap items-center gap-2 text-sm">
              <span className="text-slate-600">Thử nhanh</span>
              {examples.map(item => <button key={item.id} type="button" disabled={!!busy}
                className="rounded-full border border-slate-200 px-3 py-1.5 hover:bg-teal-50"
                onClick={() => edit(item.text, item)}>
                {{ "PD-02-F": "Câu phóng đại", "PH-01-R": "Câu phủ định", "TM-04-R": "Câu truyền miệng" }[item.id]}
              </button>)}
            </div>}
            <label className="flex items-start gap-2 text-sm text-slate-600">
              <input className="mt-1 accent-teal-700" type="checkbox" checked={useGemini}
                disabled={!!busy} onChange={e => { setUseGemini(e.target.checked); reset(); }} />
              <span>Tôi đồng ý gửi một cụm có sẵn trong danh sách, như “có thể” hoặc “hoàn toàn”, cho Gemini nhận xét cách viết. Câu đầy đủ được giữ tại máy.</span>
            </label>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <button className="btn btn-primary" disabled={!text.trim() || !!busy}>
                {busy ? "Đang phân tích…" : "Phân tích"} <ArrowRight size={17} />
              </button>
            </div>
          </form>
          {error && <p role="alert" className="mt-4 rounded-lg bg-rose-50 p-3 text-rose-800">{error}</p>}
          {result && <section className="mt-8 space-y-4" aria-label="Kết quả">
            <div role="status" className="rounded-xl border border-slate-200 bg-white p-5">
              <h2 className="text-sm font-semibold text-slate-600">Dự đoán của mô hình</h2>
              <p className={result.label ? "text-2xl font-bold text-teal-800" : "text-2xl font-bold text-rose-800"}>
                {label(result.label)} · {percent.format(result.label ? result.probabilities.real : result.probabilities.fake)}
              </p>
              {sample && <p className="text-sm text-slate-600">Nhãn mẫu đối chiếu · {label(Number(sample.label))}</p>}
            </div>
            <Explanation value={result.explanation} />
            <Language value={result.explanation} />
            {result.truncated && <p className="text-sm text-amber-800">Văn bản vượt giới hạn độ dài và đã được cắt bớt.</p>}
            <details className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm">
              <summary className="cursor-pointer font-semibold">Xem văn bản sau tiền xử lý</summary>
              <p className="mt-2 whitespace-pre-wrap break-words">{result.text}</p>
            </details>
            <details className="rounded-xl border border-slate-200 bg-white p-4">
              <summary className="cursor-pointer font-semibold">Occlusion, LIME và tải báo cáo</summary>
              <div className="mt-4 space-y-4">
                <Occlusion result={result} />
                <LimeResult result={result} />
              </div>
            </details>
          </section>}
          <p className="mt-7 text-xs text-slate-600">Kết quả là dự đoán của mô hình. Hãy đối chiếu thông tin y tế với nguồn đáng tin cậy.</p>
        </>}
      </main>
    </div>
  );
}


const fallback = {
  no_marker: "Không có cụm phù hợp để gửi Gemini.",
  local_only: "Gemini chỉ dùng khi truy cập trực tiếp trên máy chủ.",
  insufficient: "Chưa đủ bằng chứng để gọi Gemini.",
  missing_key: "Máy chủ chưa có khóa Gemini.",
  configuration: "Kiểm tra khóa và quyền truy cập Gemini.",
  quota: "Gemini đang giới hạn lượt gọi.",
  unavailable: "Gemini chưa trả về lời giải thích có thể xác nhận.",
};

function Explanation({ value }) {
  const ev = value.evidence;
  return (
    <section className="space-y-4 rounded-xl border border-teal-200 bg-teal-50 p-5 text-slate-800">
      <div>
        <h3 className="font-bold text-teal-900">Điều gì ảnh hưởng đến dự đoán?</h3>
        <p className="mt-2 break-words leading-relaxed">{value.text}</p>
        {ev.before != null && (
          <p className="mt-2 text-sm tabular-nums text-teal-900">
            Xác suất {ev.label} · {percent.format(ev.before)} → {percent.format(ev.after)}
          </p>
        )}
        {value.note && <p className="mt-2 text-sm text-slate-600">{value.note}</p>}
      </div>
    </section>
  );
}

function Language({ value }) {
  if (!value.comment && !fallback[value.status]) return null;
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4">
      {value.comment && (
        <div className="space-y-2">
          <h4 className="font-semibold">Cách diễn đạt · {value.source === "gemini" ? "Gemini" : "Nhận xét tại máy"}</h4>
          <p className="mt-1">{value.comment}</p>
          <p className="mt-2 text-xs text-slate-600">Nhận xét này chỉ nói về cách viết. Cần kiểm chứng nội dung với nguồn đáng tin cậy.</p>
        </div>
      )}
      {fallback[value.status] && <p className="text-sm text-slate-600">{fallback[value.status]}</p>}
    </section>
  );
}
