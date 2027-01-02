"""QCRCL backend modules (Day 1–Day 11).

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
    qr_context_extractor: Day 8 optional OCR / manual QR surrounding context extraction.
    context_purpose_analyzer: Day 8 rule-based intended purpose classifier.
    destination_purpose_analyzer: Day 8 evidence-based destination purpose classifier.
    context_route_consistency: Day 8 configurable 0-100 QCRCL consistency analyzer.
    qcrcl_explanation: Day 8 grounded plain-language QCRCL explanation builder.
    qcrcl_feature_extractor: Day 9 label-free QCRCL context-route ML feature extractor.
    qcrcl_predictor: Day 9 cached experimental consistency model inference wrapper.
    risk_explainer: Day 10 unified non-averaging explainable risk intelligence engine.
    report_generator: Day 10 sanitized JSON and PyMuPDF PDF report generator.
    qcrcl_evaluator: Day 11 QCRCL reliability evaluator & URL-baseline comparator.
"""
