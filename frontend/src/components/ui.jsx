import {
  AlertTriangle,
  CheckCircle2,
  Info,
  Loader2,
  RefreshCw,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import {
  cx,
  formatProbability,
  getLabelStyle,
} from "../lib/format.js";

export function Spinner({ className = "h-4 w-4", label = "Đang xử lý" }) {
  return (
    <span className="inline-flex items-center">
      <Loader2 className={cx("animate-spin", className)} aria-hidden="true" />
      <span className="sr-only">{label}</span>
    </span>
  );
}

export function LabelBadge({ labelName, size = "md" }) {
  const style = getLabelStyle(labelName);
  const sizeClass =
    size === "sm"
      ? "px-2 py-0.5 text-xs gap-1"
      : "px-3 py-1 text-sm gap-1.5";

  return (
    <span
      className={cx(
        "inline-flex items-center rounded-full border font-bold",
        style.badge,
        sizeClass,
      )}
    >
      <span className={cx("h-1.5 w-1.5 rounded-full", style.dot)} aria-hidden="true" />
      <span>{labelName || "—"}</span>
      <span className="font-medium opacity-80">{" · "}{style.vi}</span>
    </span>
  );
}

export function ProbabilityBars({ probabilities, compact = false }) {
  const rows = [
    { key: "fake", label: "Fake", vi: "Tin giả", value: probabilities?.fake },
    { key: "real", label: "Real", vi: "Thông tin thật", value: probabilities?.real },
  ];

  return (
    <div className={cx("space-y-3", compact && "space-y-2.5")}>
      {rows.map((row) => {
        const style = getLabelStyle(row.key === "fake" ? "Fake" : "Real");
        const numeric = Number(row.value);
        const width = Number.isFinite(numeric)
          ? Math.min(100, Math.max(0, numeric * 100))
          : 0;
        return (
          <div key={row.key}>
            <div className="mb-1 flex items-baseline justify-between gap-3">
              <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-700">
                <span className={cx("h-1.5 w-1.5 rounded-full", style.dot)} aria-hidden="true" />
                {row.label}
                <span className="font-normal text-slate-500">· {row.vi}</span>
              </span>
              <span className={cx("text-sm font-bold tabular-nums", style.text)}>
                {formatProbability(row.value)}
              </span>
            </div>
            <div
              className={cx(
                "w-full overflow-hidden rounded-full bg-slate-100",
                compact ? "h-2" : "h-2.5",
              )}
              role="progressbar"
              aria-label={`Xác suất ${row.label} (${row.vi})`}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Number.isFinite(numeric) ? Math.round(width) : 0}
            >
              <div
                className={cx("h-full rounded-full transition-all duration-500", style.bar)}
                style={{ width: `${width}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

const BANNER_STYLES = {
  error: {
    wrap: "border-rose-200 bg-rose-50 text-rose-900",
    icon: "text-rose-600",
    Icon: XCircle,
    title: "Đã xảy ra lỗi",
  },
  warning: {
    wrap: "border-amber-200 bg-amber-50 text-amber-900",
    icon: "text-amber-600",
    Icon: AlertTriangle,
    title: "Cần lưu ý",
  },
  success: {
    wrap: "border-emerald-200 bg-emerald-50 text-emerald-900",
    icon: "text-emerald-600",
    Icon: CheckCircle2,
    title: "Thành công",
  },
  info: {
    wrap: "border-sky-200 bg-sky-50 text-sky-900",
    icon: "text-sky-600",
    Icon: Info,
    title: "Thông tin",
  },
};

export function AlertBanner({
  tone = "info",
  title,
  message,
  children,
  onRetry,
  retryLabel = "Thử lại",
  retrying = false,
  className,
}) {
  const config = BANNER_STYLES[tone] || BANNER_STYLES.info;
  const Icon = config.Icon;

  return (
    <div
      className={cx("rounded-xl border p-4 text-sm", config.wrap, className)}
      role={tone === "error" ? "alert" : "status"}
    >
      <div className="flex items-start gap-3">
        <Icon className={cx("mt-0.5 h-5 w-5 shrink-0", config.icon)} aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <p className="font-semibold">{title || config.title}</p>
          {message ? <p className="mt-1 leading-relaxed opacity-90">{message}</p> : null}
          {children}
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              disabled={retrying}
              className="mt-3 inline-flex items-center gap-2 rounded-lg border border-current bg-white/60 px-3 py-1.5 text-xs font-semibold transition hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-current focus-visible:ring-offset-1 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {retrying ? (
                <Spinner className="h-3.5 w-3.5" label="Đang thử lại" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              {retryLabel}
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function InfoNote({ tone = "info", title, children, className }) {
  return (
    <AlertBanner tone={tone} title={title} className={className}>
      <div className="mt-1 leading-relaxed opacity-90">{children}</div>
    </AlertBanner>
  );
}

export function DisclaimerBox({ tone = "neutral" }) {
  const isWarning = tone === "warning";
  return (
    <div
      className={cx(
        "rounded-xl border p-4 text-sm leading-relaxed",
        isWarning
          ? "border-amber-200 bg-amber-50/70 text-amber-900"
          : "border-slate-200 bg-slate-50 text-slate-600",
      )}
    >
      <div className="flex items-start gap-2.5">
        <ShieldAlert
          className={cx(
            "mt-0.5 h-4 w-4 shrink-0",
            isWarning ? "text-amber-600" : "text-slate-500",
          )}
          aria-hidden="true"
        />
        <p>
          <strong className={isWarning ? "text-amber-950" : "text-slate-800"}>
            Lưu ý:
          </strong>{" "}
          Mô hình phân loại dựa trên mẫu ngôn ngữ, không xác minh tính đúng đắn của sự
          kiện. Người đọc cần đối chiếu với nguồn tin y tế đáng tin cậy; kết quả không
          phải lời khuyên y khoa.
        </p>
      </div>
    </div>
  );
}

export function EmptyState({ icon: Icon, title, description, children, className }) {
  return (
    <div
      className={cx(
        "flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50/60 px-6 py-10 text-center",
        className,
      )}
    >
      {Icon ? <Icon className="mb-3 h-8 w-8 text-slate-500" aria-hidden="true" /> : null}
      {title ? <p className="text-sm font-semibold text-slate-700">{title}</p> : null}
      {description ? (
        <p className="mt-1 max-w-md text-sm leading-relaxed text-slate-500">{description}</p>
      ) : null}
      {children}
    </div>
  );
}

export function SectionHeading({
  id,
  eyebrow,
  title,
  description,
  right,
  className,
}) {
  return (
    <div
      className={cx(
        "flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between",
        className,
      )}
    >
      <div className="min-w-0">
        {eyebrow ? (
          <p className="mb-1 text-xs font-semibold uppercase tracking-wider text-teal-700">
            {eyebrow}
          </p>
        ) : null}
        <h2 id={id} className="text-lg font-bold tracking-tight text-slate-900">{title}</h2>
        {description ? (
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            {description}
          </p>
        ) : null}
      </div>
      {right ? <div className="shrink-0">{right}</div> : null}
    </div>
  );
}

export function MetaItem({ label, value, className }) {
  return (
    <div className={cx("rounded-lg border border-slate-200 bg-white px-3 py-2", className)}>
      <dt className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
        {label}
      </dt>
      <dd className="mt-0.5 text-sm font-medium text-slate-700">{value}</dd>
    </div>
  );
}
