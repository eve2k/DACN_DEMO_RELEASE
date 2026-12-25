/**
 * Lớp gọi API dùng chung. Mọi lỗi được chuẩn hóa thành `ApiError` với thông báo
 * tiếng Việt để giao diện hiển thị trực tiếp cho người dùng.
 */

export class ApiError extends Error {
  constructor(message, { status = 0, detail = "", kind = "unknown" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.kind = kind;
  }
}

const NETWORK_MESSAGE =
  "Không kết nối được máy chủ. Hãy kiểm tra FastAPI đang chạy tại http://127.0.0.1:8000 rồi thử lại.";

async function request(path, { method = "GET", body } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(NETWORK_MESSAGE, { kind: "network" });
  }

  const raw = await response.text();
  let data = null;
  if (raw) {
    try {
      data = JSON.parse(raw);
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    const detail =
      data && typeof data.detail === "string"
        ? data.detail
        : data && data.detail
          ? JSON.stringify(data.detail)
          : "";

    let message = `Máy chủ trả về lỗi ${response.status}.`;
    let kind = "http";

    if (response.status === 422) {
      kind = "validation";
      message = "Dữ liệu không hợp lệ. Hãy kiểm tra lại văn bản hoặc tham số gửi lên.";
    } else if (response.status === 503) {
      kind = "unavailable";
      message = "Mô hình chưa sẵn sàng hoặc thiếu trọng số trên máy chủ.";
    } else if (response.status === 404) {
      kind = "not_found";
      message = "Không tìm thấy tài nguyên hoặc API trên máy chủ.";
    } else if (response.status >= 500) {
      kind = "server";
      message = "Máy chủ gặp lỗi khi xử lý yêu cầu.";
    }

    throw new ApiError(detail ? `${message} Chi tiết: ${detail}` : message, {
      status: response.status,
      detail,
      kind,
    });
  }

  if (data === null) {
    throw new ApiError(
      "Phản hồi từ máy chủ không hợp lệ (không phải JSON). Hãy kiểm tra lại API.",
      { status: response.status, kind: "parse" },
    );
  }

  return data;
}

export function getHealth() {
  return request("/health");
}

export function predict(text, model) {
  return request("/predict", {
    method: "POST",
    body: { text, model },
  });
}

export function getChallenge() { return request("/challenge"); }

export function explain({ text, model, version, useGemini = false, readerMode = false, numSamples = 1000, numFeatures = 10 }) {
  return request("/explain", {
    method: "POST",
    body: {
      text,
      model,
      version,
      use_gemini: useGemini,
      reader_mode: readerMode,
      share_marker: readerMode && useGemini,
      num_samples: Number(numSamples),
      num_features: Number(numFeatures),
    },
  });
}

export function getDashboard() {
  return request("/dashboard");
}

export function getHistory() {
  return request("/history");
}

export function setHistoryEnabled(enabled) {
  return request("/history/settings", {
    method: "PUT",
    body: { enabled: Boolean(enabled) },
  });
}

export function clearHistory() {
  return request("/history", { method: "DELETE" });
}

export { NETWORK_MESSAGE };
