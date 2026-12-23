# QCRCL — Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI

> **Phase Status:** **Day 1 — Foundation & Initial Setup**
> No trained AI/ML model is active in this phase. Risk indicators are basic static placeholder rules only.

---

## Project Overview

Malicious QR codes can redirect users to phishing websites, fraudulent payment pages, fake login portals, and impersonated services.

The long-term goal of **QCRCL** (deadline: **January 4, 2027**) is to detect QR code risks by learning the consistency between a QR code's **surrounding visual/text context** and its **actual destination route**, with explainable scoring.

**Day 1** intentionally builds only the clean, secure, modular foundation:

1. Clean project directory structure
2. Python Flask backend with security headers and error handling
3. Modern responsive dark cybersecurity frontend (glassmorphism UI)
4. Drag-and-drop QR image upload with live preview
5. Offline QR decoding via OpenCV (`cv2.QRCodeDetector`, optional `pyzbar` fallback)
6. Offline URL syntax validation & payload classification (URL, UPI, Wi-Fi, mailto, tel, SMS, unsafe schemes, plain text)
7. Preliminary rule-based indicator checks (clearly labeled as a placeholder, **not** an AI model)
8. Safe result display (decoded URLs are rendered as inert plain text and never opened automatically)
9. Automated Day 1 test suite

---

## Folder Structure

```text
qr_risk_detection/
│
├── app.py                  # Flask application, routes, secure upload pipeline & error handlers
├── requirements.txt        # Python dependencies
├── README.md               # Setup and usage instructions
├── .gitignore              # Ignores venv, caches, and temporary uploads
│
├── modules/
│   ├── __init__.py
│   ├── qr_decoder.py       # OpenCV multi-pass QR decoder (optional pyzbar fallback)
│   ├── url_validator.py    # Offline URL syntax validator & content classifier
│   └── risk_analyzer.py    # Day 1 rule-based placeholder indicators (NOT AI/ML)
│
├── templates/
│   ├── index.html          # Main QR upload dashboard
│   └── result.html         # Preliminary scan report page
│
├── static/
│   ├── css/
│   │   └── style.css       # Dark cybersecurity theme & responsive layout
│   ├── js/
│   │   └── script.js       # Drag-and-drop upload, preview, validation, copy & JSON export
│   └── images/
│
├── uploads/                # Temporary server-side image storage (gitignored)
│
└── tests/
    ├── __init__.py
    └── test_day1.py        # Unit & integration tests for Day 1
```

---

## Setup & Installation (Windows PowerShell)

1. Navigate into the project directory:

   ```powershell
   cd "qr_risk_detection"
   ```

2. *(Recommended)* Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install required packages:

   ```powershell
   pip install -r requirements.txt
   ```

   *(If you are not using a virtual environment, run `py -m pip install -r requirements.txt`.)*

> **Note on `pyzbar` (optional):** OpenCV's built-in `QRCodeDetector` works out of the box on Windows without external binaries. `pyzbar` is left commented in `requirements.txt` because it requires `libzbar` / Visual C++ Redistributable on Windows. If you install it later, `modules/qr_decoder.py` automatically detects and enables it as a fallback.

---

## Running the Application

Start the local Flask development server:

```powershell
py app.py
```

*(Or `python app.py` if your virtual environment is active.)*

Then open your browser at:

```text
http://127.0.0.1:5000
```

To enable Flask debug reloader during development:

```powershell
$env:FLASK_DEBUG="1"
py app.py
```

---

## Running the Day 1 Tests

```powershell
py -m unittest discover -s tests -v
```

---

## API Endpoints (Day 1)

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Main QR scanner dashboard |
| `POST` | `/scan` | Upload QR image (`qr_image`) and render `result.html` |
| `POST` | `/api/scan` | Upload QR image (`qr_image`) and receive JSON response |
| `GET` | `/uploads/<filename>` | Safely serve generated preview images |
| `GET` | `/health` | Health check (`ai_model_loaded: false`) |

---

## Security Practices Implemented

- Upload extension whitelist (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `GIF`)
- Actual image byte verification using Pillow (`Image.verify()`)
- Maximum upload size limit (`5 MB`) with HTTP `413` handling
- Randomized UUID filenames using `werkzeug.utils.secure_filename`
- Strict filename regex check on `/uploads/<filename>` to block path traversal
- Baseline response headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`
- **No automatic redirects or HTTP fetches** of decoded QR URLs
- Decoded payloads rendered strictly as escaped plain text (never clickable `<a>` links or raw HTML)

---

## Planned Future Phases (Not Implemented Yet)

- Trained ML/AI URL phishing detection
- Destination website content analysis
- Domain identity & reputation checks
- Redirect chain inspection
- OCR and surrounding QR context extraction
- Context-route consistency learning (QCRCL novelty)
- Mismatch sample generation
- Explainable AI risk scoring
- Model evaluation & benchmarking
