/**
 * QCRCL — Day 1 Frontend Interactions
 * Handles drag-and-drop upload, client-side file checks, QR image preview,
 * loading indicator, safe clipboard copy, and JSON report download.
 */

(function () {
  "use strict";

  // -------------------------------------------------------------------------
  // Scanner Page (index.html)
  // -------------------------------------------------------------------------
  const scanForm = document.getElementById("scanForm");
  if (scanForm) {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("qrInput");
    const previewEmpty = document.getElementById("previewEmpty");
    const previewFilled = document.getElementById("previewFilled");
    const previewImage = document.getElementById("previewImage");
    const metaFileName = document.getElementById("metaFileName");
    const metaFileSize = document.getElementById("metaFileSize");
    const metaFileDims = document.getElementById("metaFileDims");
    const clearFileBtn = document.getElementById("clearFileBtn");
    const clientAlert = document.getElementById("clientAlert");
    const clientAlertText = document.getElementById("clientAlertText");
    const submitBtn = document.getElementById("scanSubmitBtn");
    const btnLabel = submitBtn ? submitBtn.querySelector(".btn-label") : null;
    const btnSpinner = submitBtn ? submitBtn.querySelector(".btn-spinner") : null;

    const maxMb = Number(scanForm.dataset.maxMb || 5);
    const maxBytes = maxMb * 1024 * 1024;
    const allowedExts = (scanForm.dataset.allowed || "png,jpg,jpeg,webp,bmp,gif")
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);

    function showAlert(message) {
      if (!clientAlert || !clientAlertText) return;
      clientAlertText.textContent = message;
      clientAlert.classList.remove("hidden");
    }

    function hideAlert() {
      if (!clientAlert) return;
      clientAlert.classList.add("hidden");
    }

    function formatBytes(bytes) {
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function resetPreview() {
      fileInput.value = "";
      previewImage.src = "";
      previewFilled.classList.add("hidden");
      previewEmpty.classList.remove("hidden");
      clearFileBtn.classList.add("hidden");
      metaFileName.textContent = "—";
      metaFileSize.textContent = "—";
      metaFileDims.textContent = "—";
    }

    function validateFile(file) {
      if (!file) {
        return "Please choose a QR code image file before scanning.";
      }

      const nameParts = file.name.split(".");
      const ext = nameParts.length > 1 ? nameParts.pop().toLowerCase() : "";
      if (!allowedExts.includes(ext)) {
        return `Unsupported file type (.${ext || "unknown"}). Allowed: ${allowedExts
          .map((e) => e.toUpperCase())
          .join(", ")}.`;
      }

      if (file.size === 0) {
        return "The selected file is empty.";
      }

      if (file.size > maxBytes) {
        return `File exceeds the ${maxMb} MB upload limit (${formatBytes(file.size)}).`;
      }

      return null;
    }

    function renderPreview(file) {
      const error = validateFile(file);
      if (error) {
        resetPreview();
        showAlert(error);
        return false;
      }

      hideAlert();
      metaFileName.textContent = file.name;
      metaFileSize.textContent = formatBytes(file.size);
      metaFileDims.textContent = "Reading...";

      const reader = new FileReader();
      reader.onload = function (event) {
        previewImage.onload = function () {
          metaFileDims.textContent = `${previewImage.naturalWidth} × ${previewImage.naturalHeight} px`;
        };
        previewImage.onerror = function () {
          resetPreview();
          showAlert("Could not preview this file. It may be corrupted or not a valid image.");
        };
        previewImage.src = event.target.result;
        previewEmpty.classList.add("hidden");
        previewFilled.classList.remove("hidden");
        clearFileBtn.classList.remove("hidden");
      };
      reader.readAsDataURL(file);
      return true;
    }

    // Standard file picker change
    fileInput.addEventListener("change", function () {
      const file = fileInput.files && fileInput.files[0];
      if (!file) {
        resetPreview();
        return;
      }
      renderPreview(file);
    });

    // Clear selected file
    clearFileBtn.addEventListener("click", function () {
      resetPreview();
      hideAlert();
    });

    // Drag-and-drop highlight and drop handling
    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("drag-over");
      });
    });

    dropzone.addEventListener("drop", function (e) {
      const droppedFiles = e.dataTransfer && e.dataTransfer.files;
      if (!droppedFiles || !droppedFiles.length) return;

      const file = droppedFiles[0];
      // Assign dropped file into the hidden input using DataTransfer when supported.
      try {
        const dt = new DataTransfer();
        dt.items.add(file);
        fileInput.files = dt.files;
      } catch (_err) {
        // Older browsers may reject programmatic FileList assignment.
      }
      renderPreview(file);
    });

    // Keyboard accessibility for dropzone
    dropzone.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    // Form submit check + loading state
    scanForm.addEventListener("submit", function (e) {
      const file = fileInput.files && fileInput.files[0];
      const error = validateFile(file);
      if (error) {
        e.preventDefault();
        showAlert(error);
        return;
      }

      hideAlert();
      if (submitBtn) {
        submitBtn.disabled = true;
      }
      if (btnLabel) {
        btnLabel.textContent = "Scanning QR...";
      }
      if (btnSpinner) {
        btnSpinner.classList.remove("hidden");
      }
    });
  }

  // -------------------------------------------------------------------------
  // Result Page (result.html)
  // -------------------------------------------------------------------------
  const copyBtn = document.getElementById("copyPayloadBtn");
  const payloadEl = document.getElementById("decodedPayloadText");

  if (copyBtn && payloadEl) {
    copyBtn.addEventListener("click", async function () {
      const text = payloadEl.textContent || "";
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        } else {
          const area = document.createElement("textarea");
          area.value = text;
          area.setAttribute("readonly", "");
          area.style.position = "absolute";
          area.style.left = "-9999px";
          document.body.appendChild(area);
          area.select();
          document.execCommand("copy");
          document.body.removeChild(area);
        }
        const original = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = original;
        }, 1600);
      } catch (_err) {
        copyBtn.textContent = "Copy failed";
      }
    });
  }

  const downloadBtn = document.getElementById("downloadReportBtn");
  const reportDataScript = document.getElementById("scanReportData");

  if (downloadBtn && reportDataScript) {
    downloadBtn.addEventListener("click", function () {
      try {
        const parsed = JSON.parse(reportDataScript.textContent || "{}");
        const formatted = JSON.stringify(parsed, null, 2);
        const blob = new Blob([formatted], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        const scanId = parsed.scan_id || "report";
        link.href = url;
        link.download = `qcrcl_day1_${scanId}.json`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
      } catch (_err) {
        downloadBtn.textContent = "Export Failed";
      }
    });
  }
})();
