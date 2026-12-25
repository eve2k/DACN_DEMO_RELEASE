import rows from "../experimentResults.json";


import challenge from "../challengeResults.json";
const correct = challenge.reduce((sum, group) => sum + group.correct, 0);
const total = challenge.reduce((sum, group) => sum + group.n, 0);
const arms = { official: "Bản gốc", retrained: "Lọc mở rộng" };
const pct = new Intl.NumberFormat("vi-VN", { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const delta = new Intl.NumberFormat("vi-VN", { signDisplay: "exceptZero", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const differences = rows.map(row => ({
  ...row,
  change: (row.macro_f1 - rows.find(base => base.model === row.model && base.arm === "official").macro_f1) * 100,
}));
const maxChange = Math.max(...differences.map(row => Math.abs(row.change)), 0.1);
const maxErrors = Math.max(...rows.map(row => row.errors), 1);

function ResultsTable({ title, headers, values }) {
  return (
    <section className="space-y-3">
      <h2 className="text-xl font-bold">{title}</h2>
      <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white">
        <table className="w-full min-w-[39rem] text-sm" aria-label={title}>
          <thead className="bg-slate-100 text-left">
            <tr>{["Phiên bản", ...headers].map(title =>
              <th key={title} scope="col" className="px-4 py-3">{title}</th>)}</tr>
          </thead>
          <tbody>
            {differences.map(row => <tr key={row.model + row.arm} className="border-t border-slate-200">
              <th scope="row" className="px-4 py-3 text-left">{arms[row.arm]}</th>
              {values(row).map((value, index) => <td key={index} className="px-4 py-3 tabular-nums">{value}</td>)}
            </tr>)}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function ExperimentResults() {
  return (
    <section className="space-y-8">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Kết quả thực nghiệm</h1>
        <p className="mt-2 text-slate-600">So sánh trên cùng 8.759 mẫu xác thực. Bản gốc vẫn qua chuẩn hóa và tách từ. Bản lọc mở rộng có thêm bước lọc cụm dẫn nhập, xử lý dòng trùng và huấn luyện lại.</p>
      </header>
      <section className="space-y-3">
        <h2 className="text-xl font-bold">{total} câu thử thách · Sau lọc</h2>
        <p>Dự đoán đúng {correct}/{total} câu ({pct.format(correct / total)}) theo nhãn của nhóm. Bộ câu này tách biệt với tập xác thực.</p>
        <div className="overflow-x-auto rounded-xl border bg-white">
          <table className="w-full text-sm">
            <thead><tr><th className="p-3 text-left">Nhóm</th><th>Số câu đúng</th><th>Tỉ lệ đúng</th></tr></thead>
            <tbody>{challenge.map(r => <tr key={r.group} className="border-t text-center">
              <th className="p-3 text-left">{r.group}</th><td>{r.correct}/{r.n}</td><td>{pct.format(r.correct / r.n)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </section>
      <ResultsTable title="Chỉ số trước và sau lọc"
        headers={["Macro F1", "Độ chính xác", "Recall tin giả", "Δ Macro F1 (điểm %)"]}
        values={r => [pct.format(r.macro_f1), pct.format(r.accuracy), pct.format(r.fake_recall), delta.format(r.change)]} />
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5">
          <h2 className="text-lg font-bold">Thay đổi Macro F1 so với bản gốc</h2>
          <p className="text-sm text-slate-600">Đơn vị điểm phần trăm. Trái là giảm, phải là tăng.</p>
          {differences.filter(row => row.arm !== "official").map(row => (
            <div key={row.model + row.arm}>
              <div className="mb-1 flex justify-between gap-2 text-sm">
                <span>{arms[row.arm]}</span>
                <strong>{delta.format(row.change)}</strong>
              </div>
              <div className="relative h-3 rounded bg-slate-100" aria-hidden="true">
                <span className="absolute left-1/2 h-full border-l border-slate-500" />
                <span className={row.change < 0 ? "absolute right-1/2 h-full bg-rose-600" : "absolute left-1/2 h-full bg-teal-700"}
                  style={{ width: (Math.abs(row.change) / maxChange * 50) + "%" }} />
              </div>
            </div>
          ))}
        </section>
        <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5">
          <h2 className="text-lg font-bold">Số lỗi theo hai hướng</h2>
          <p className="text-sm"><span className="text-blue-800">■ Tin giả bị bỏ sót</span> · <span className="text-orange-800">■ Tin thật bị gán giả</span></p>
          {differences.map(row => (
            <div key={row.model + row.arm}>
              <div className="mb-1 flex justify-between gap-2 text-xs">
                <span>{arms[row.arm]}</span><strong>{row.errors}</strong>
              </div>
              <div className="flex h-2.5 overflow-hidden rounded bg-slate-100" aria-hidden="true">
                <span className="bg-blue-700" style={{ width: (row.fr / maxErrors * 100) + "%" }} />
                <span className="bg-orange-700" style={{ width: (row.rf / maxErrors * 100) + "%" }} />
              </div>
            </div>
          ))}
        </section>
      </div>
      <ResultsTable title="Chi tiết dự đoán sai"
        headers={["Tin giả bị bỏ sót", "Tin thật bị gán giả", "Tổng lỗi"]}
        values={r => [r.fr, r.rf, r.errors]} />

    </section>
  );
}
