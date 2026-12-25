const pct = new Intl.NumberFormat("vi-VN", { style: "percent", minimumFractionDigits: 2 });
const delta = new Intl.NumberFormat("vi-VN", { signDisplay: "always", minimumFractionDigits: 2, maximumFractionDigits: 2 });

export default function Occlusion({ result }) {
  const { rows, reason, tested } = result.occlusion;
  return (
    <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-5 text-sm">
      <h3 className="text-lg font-bold">Bỏ từng cụm từ · Occlusion</h3>
      {reason ? <p>{reason}</p> : <>
        <p>Xác suất <strong>{result.label ? "tin thật" : "tin giả"}</strong> trước và sau khi bỏ một cụm ở vị trí ghi dưới đây, kể cả khi dự đoán đổi nhãn.</p>
        <p>Hiển thị {rows.length}/{tested} cụm theo độ lớn thay đổi. Chênh lệch = sau − trước, tính bằng điểm phần trăm.</p>
        <div className="overflow-x-auto">
          <table className="w-full text-right tabular-nums">
            <thead><tr><th className="text-left">Cụm đã bỏ</th><th>Trước</th><th>Sau</th><th>Chênh lệch</th></tr></thead>
            <tbody>{rows.map(row => (
              <tr key={row.start} className="border-t border-slate-100">
                <th scope="row" className="py-2 text-left">{row.phrase} <small className="font-normal text-slate-500">· ký tự {row.start + 1}–{row.end}</small></th>
                <td className="px-2">{pct.format(row.before)}</td><td>{pct.format(row.after)}</td>
                <td className="pl-3 font-semibold">{delta.format(row.delta_pp)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="text-amber-800">Bỏ cụm từ có thể làm thay đổi nghĩa, đặc biệt với câu phủ định. Mức thay đổi chỉ phản ánh phản ứng của mô hình.</p>
      </>}
    </section>
  );
}
