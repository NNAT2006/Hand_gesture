// script.js — Điều khiển webcam, cập nhật trạng thái & tương tác bảng cử chỉ mẫu
// Không dùng framework cồng kềnh, giữ code thuần tối ưu hiệu năng.

const els = {
  modeBadge: document.getElementById("mode-badge"),
  btnStart: document.getElementById("btn-start"),
  btnPause: document.getElementById("btn-pause"),
  btnResume: document.getElementById("btn-resume"),
  btnStop: document.getElementById("btn-stop"),
  btnAdd: document.getElementById("btn-add"),
  btnBackspace: document.getElementById("btn-backspace"),
  btnClear: document.getElementById("btn-clear"),
  resultLetter: document.getElementById("result-letter"),
  resultCategory: document.getElementById("result-category"),
  resultDescription: document.getElementById("result-description"),
  confidenceBar: document.getElementById("confidence-bar"),
  confidenceLabel: document.getElementById("confidence-label"),
  textOutput: document.getElementById("text-output"),

  // Bảng cử chỉ mẫu
  tabGrid: document.getElementById("tab-grid"),
  tabChart: document.getElementById("tab-chart"),
  viewGrid: document.getElementById("view-grid"),
  viewChart: document.getElementById("view-chart"),
  btnZoomChart: document.getElementById("btn-zoom-chart"),
  chartImage: document.getElementById("chart-image"),

  // Modal phóng to
  modal: document.getElementById("image-modal"),
  modalClose: document.getElementById("modal-close"),
  modalTitle: document.getElementById("modal-title"),
  modalImg: document.getElementById("modal-img"),
  modalDesc: document.getElementById("modal-desc"),
};

const MODE_LABELS = {
  stopped: "Đã dừng",
  running: "Đang nhận diện",
  paused: "Tạm dừng",
};

let currentActiveLabel = null;

async function postControl(action) {
  try {
    await fetch(`/control/${action}`, { method: "POST" });
  } catch (err) {
    console.error("Lỗi gọi API điều khiển:", err);
  }
  refreshStatus();
}

function setButtonsForMode(mode) {
  els.btnStart.disabled = mode !== "stopped";
  els.btnPause.disabled = mode !== "running";
  els.btnResume.disabled = mode !== "paused";
  els.btnStop.disabled = mode === "stopped";

  els.modeBadge.textContent = MODE_LABELS[mode] || mode;
  els.modeBadge.className = `mode-badge mode-${mode}`;
}

function updateActiveGestureCard(label) {
  if (label === currentActiveLabel) return;
  currentActiveLabel = label;

  const cards = document.querySelectorAll(".gesture-card");
  cards.forEach((card) => {
    if (label && card.dataset.gesture === label) {
      card.classList.add("active");
    } else {
      card.classList.remove("active");
    }
  });
}

async function refreshStatus() {
  try {
    const res = await fetch("/status");
    const data = await res.json();

    setButtonsForMode(data.mode);

    if (data.label) {
      els.resultLetter.textContent = data.display;
      els.resultCategory.textContent = data.category;
      els.resultDescription.textContent = data.description;
      updateActiveGestureCard(data.label);
    } else {
      els.resultLetter.textContent = "?";
      els.resultCategory.textContent = data.mode === "running"
        ? "Chưa có tay trong khung hình"
        : "Bấm \"Bắt đầu\" để mở camera";
      els.resultDescription.textContent =
        "Đưa tay vào khung hình và giữ đúng ký hiệu vài giây để hệ thống chốt kết quả.";
      updateActiveGestureCard(null);
    }

    els.confidenceBar.style.width = `${data.confidence}%`;
    els.confidenceLabel.textContent = `Độ tin cậy: ${data.confidence}%`;

    els.textOutput.textContent = data.text_output || "";

    if (!data.model_ready) {
      els.resultDescription.textContent =
        "Chưa có model đã huấn luyện — hãy chạy 'python train_model.py' trước.";
    }
  } catch (err) {
    console.error("Lỗi lấy trạng thái:", err);
  }
}

// Điều khiển nút bấm
els.btnStart.addEventListener("click", () => postControl("start"));
els.btnPause.addEventListener("click", () => postControl("pause"));
els.btnResume.addEventListener("click", () => postControl("resume"));
els.btnStop.addEventListener("click", () => postControl("stop"));
els.btnAdd.addEventListener("click", () => postControl("add_char"));
els.btnBackspace.addEventListener("click", () => postControl("backspace"));
els.btnClear.addEventListener("click", () => postControl("clear_text"));

// Chuyển đổi Tab: Lưới thẻ vs Bảng tổng hợp
if (els.tabGrid && els.tabChart) {
  els.tabGrid.addEventListener("click", () => {
    els.tabGrid.classList.add("active");
    els.tabChart.classList.remove("active");
    els.viewGrid.style.display = "block";
    els.viewChart.style.display = "none";
  });

  els.tabChart.addEventListener("click", () => {
    els.tabChart.classList.add("active");
    els.tabGrid.classList.remove("active");
    els.viewGrid.style.display = "none";
    els.viewChart.style.display = "block";
  });
}

// Mở modal xem phóng to ký hiệu
function openModal(title, imgSrc, desc) {
  els.modalTitle.textContent = title;
  els.modalImg.src = imgSrc;
  els.modalDesc.textContent = desc || "";
  els.modal.style.display = "flex";
}

function closeModal() {
  els.modal.style.display = "none";
  els.modalImg.src = "";
}

// Bắt sự kiện click vào từng thẻ cử chỉ trong lưới
document.querySelectorAll(".gesture-card").forEach((card) => {
  card.addEventListener("click", () => {
    const letter = card.dataset.display;
    const img = card.dataset.img;
    openModal(
      `Ký hiệu ngón tay: "${letter}"`,
      img,
      `Hình ảnh mẫu cử chỉ chữ cái "${letter}" theo chuẩn Thông tư 17/2020/TT-BGDĐT. Hãy đưa tay lên trước camera và uốn các ngón tay theo hình mẫu này.`
    );
  });
});

// Bắt sự kiện xem toàn màn hình bảng ảnh tổng hợp
if (els.btnZoomChart) {
  els.btnZoomChart.addEventListener("click", () => {
    openModal(
      "Bảng tổng hợp chữ cái ngón tay theo Thông tư 17/2020/TT-BGDĐT",
      els.chartImage.src,
      "Toàn bộ 23 chữ cái ngón tay cơ bản tiếng Việt. Bạn có thể nhìn vào bảng này để luyện tập các ký hiệu."
    );
  });
}
if (els.chartImage) {
  els.chartImage.addEventListener("click", () => {
    if (els.btnZoomChart) els.btnZoomChart.click();
  });
}

// Đóng modal khi bấm nút X hoặc bấm ra ngoài
if (els.modalClose) {
  els.modalClose.addEventListener("click", closeModal);
}
if (els.modal) {
  els.modal.addEventListener("click", (e) => {
    if (e.target === els.modal) closeModal();
  });
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeModal();
});

// Hỏi lại trạng thái mỗi 400ms để cập nhật video & kết quả
setInterval(refreshStatus, 400);
refreshStatus();
