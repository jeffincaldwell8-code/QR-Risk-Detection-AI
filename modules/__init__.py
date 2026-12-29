"""QCRCL backend modules (Day 1–Day 7).

Modules:
    qr_decoder: Decode QR codes from uploaded images using OpenCV (optional pyzbar fallback).
    url_validator: Safely parse and classify decoded QR content without making network requests.
    risk_analyzer: Day 1 baseline indicator checks (preserved for compatibility).
    url_feature_extractor: Day 2 + Day 5 offline URL feature extraction (42 features, tldextract PSL).
    url_analyzer: Day 2 preliminary rule-based risk scoring (0-100, provisional thresholds).
    dataset_preprocessor: Day 3 CSV cleaning, label verification, feature schema & splitting.
    dataset_analysis: Day 3 real statistics, Matplotlib/Seaborn plots & Markdown reporting.
    ml_trainer: Day 4 baseline ML training, comparison, HTTPS ablation & artifact saving.
    ml_predictor: Day 4/5 cached scikit-learn pipeline inference for Flask integration.
    domain_intelligence: Day 6 offline domain and hostname intelligence analysis.
    redirect_analyzer: Day 6 SSRF-hardened, opt-in hop-by-hop redirect chain inspector.
    website_content_analyzer: Day 7 opt-in safe HTML content parser (BeautifulSoup, SSRF-guarded).
    risk_explanation: Day 7 deduplicated evidence-based risk explanation engine.
"""
