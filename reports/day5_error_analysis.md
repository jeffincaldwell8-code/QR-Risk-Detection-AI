# Day 5 — Error Analysis of Day 4 Baseline Model

> **Inspected Model:** `HistGradientBoosting` (`1.0.0-day4-baseline`)
> **Held-Out Test Set:** `46,836` URLs (`26,970` Benign, `19,866` Phishing)
> **Total Errors:** **`154`** (`45` False Positives + `109` False Negatives)

---

## 1. Error Summary & Pattern Breakdown

### False Positives (`45` Benign URLs Flagged as Phishing — FPR = `0.00167`)
- Uses HTTP (non-HTTPS): **`0.0%`** (`0` of `45`)
- Has path segments (`> 0`): **`0.0%`**
- Has host hyphens (`> 0`): **`26.7%`**
- Has digits in hostname (`> 0`): **`11.1%`**
- Has `> 1` subdomain: **`31.1%`**
- Top public suffixes among FPs: `{'com': 7, 'manchester.sch.uk': 2, 'mi.it': 2, 'tas.edu.au': 1, 'ao.it': 1, 'net': 1}`

### False Negatives (`109` Phishing URLs Missed as Benign — FNR = `0.00549`)
- Uses HTTPS: **`100.0%`** (`109` of `109`)
- Has **zero** path segments (bare root homepage): **`100.0%`**
- Uses `.com` TLD: **`45.9%`**
- Has **zero** sensitive keywords: **`97.2%`**
- Top public suffixes among FNs: `{'com': 50, 'net': 4, 'co': 4, 'ru': 4, 'org': 3, 'com.au': 3}`

---

## 2. Example False Positives (Top 12 Highest Confidence Errors)

| # | URL (truncated) | Prob | HTTPS | Path Segs | Subdomains | Hyphens | Host Digits | TLD | Likely Cause |
| :-: | :--- | ---: | :-: | :-: | :-: | :-: | :-: | :--- | :--- |
| 1 | `https://www.st-margaretmarys.manchester.sch.uk` | `0.993` | Yes | 0 | 1 | 1 | 0 | `.manchester.sch.uk` | Benign URL looked unusual to baseline: uses HTTPS, 1 host hyphen(s), TLD=.manchester.sch.uk |
| 2 | `https://www.westulverstoneprimary.education.tas.edu.au` | `0.989` | Yes | 0 | 2 | 0 | 0 | `.tas.edu.au` | Benign URL looked unusual to baseline: uses HTTPS, 2 subdomains, TLD=.tas.edu.au |
| 3 | `https://www.comune.saint-vincent.ao.it` | `0.981` | Yes | 0 | 2 | 1 | 0 | `.ao.it` | Benign URL looked unusual to baseline: uses HTTPS, 2 subdomains, 1 host hyphen(s), TLD=.ao.it |
| 4 | `https://www.79798282.net` | `0.976` | Yes | 0 | 1 | 0 | 8 | `.net` | Benign URL looked unusual to baseline: uses HTTPS, 8 host digit(s), TLD=.net |
| 5 | `https://www.comune.cinisello-balsamo.mi.it` | `0.953` | Yes | 0 | 2 | 1 | 0 | `.mi.it` | Benign URL looked unusual to baseline: uses HTTPS, 2 subdomains, 1 host hyphen(s), TLD=.mi.it |
| 6 | `https://www.180360.com` | `0.940` | Yes | 0 | 1 | 0 | 6 | `.com` | Benign URL looked unusual to baseline: uses HTTPS, 6 host digit(s), TLD=.com |
| 7 | `https://www.112112ww.com` | `0.940` | Yes | 0 | 1 | 0 | 6 | `.com` | Benign URL looked unusual to baseline: uses HTTPS, 6 host digit(s), TLD=.com |
| 8 | `https://www.comune.pietrapertosa.pz.it` | `0.910` | Yes | 0 | 2 | 0 | 0 | `.pz.it` | Benign URL looked unusual to baseline: uses HTTPS, 2 subdomains, TLD=.pz.it |
| 9 | `https://www.nettlesworth.durham.sch.uk` | `0.906` | Yes | 0 | 1 | 0 | 0 | `.durham.sch.uk` | Benign URL looked unusual to baseline: uses HTTPS, TLD=.durham.sch.uk |
| 10 | `https://www.city.minamiawaji.hyogo.jp` | `0.883` | Yes | 0 | 1 | 0 | 0 | `.minamiawaji.hyogo.jp` | Benign URL looked unusual to baseline: uses HTTPS, TLD=.minamiawaji.hyogo.jp |
| 11 | `https://www.city.hamamatsu.shizuoka.jp` | `0.883` | Yes | 0 | 1 | 0 | 0 | `.hamamatsu.shizuoka.jp` | Benign URL looked unusual to baseline: uses HTTPS, TLD=.hamamatsu.shizuoka.jp |
| 12 | `https://www.city.chigasaki.kanagawa.jp` | `0.883` | Yes | 0 | 1 | 0 | 0 | `.chigasaki.kanagawa.jp` | Benign URL looked unusual to baseline: uses HTTPS, TLD=.chigasaki.kanagawa.jp |

---

## 3. Example False Negatives (Top 12 Missed Phishing URLs)

| # | URL (truncated) | Prob | HTTPS | Path Segs | Subdomains | Hyphens | Host Digits | TLD | Likely Cause |
| :-: | :--- | ---: | :-: | :-: | :-: | :-: | :-: | :--- | :--- |
| 1 | `https://www.rccgdrc.ca` | `0.000` | Yes | 0 | 1 | 0 | 0 | `.ca` | Phishing URL looked homepage-like: uses HTTPS, TLD=.ca |
| 2 | `https://www.dskuk.org` | `0.000` | Yes | 0 | 1 | 0 | 0 | `.org` | Phishing URL looked homepage-like: uses HTTPS, TLD=.org |
| 3 | `https://www.kidzcommunity.org` | `0.000` | Yes | 0 | 1 | 0 | 0 | `.org` | Phishing URL looked homepage-like: uses HTTPS, TLD=.org |
| 4 | `https://www.762project.org` | `0.000` | Yes | 0 | 1 | 0 | 3 | `.org` | Phishing URL looked homepage-like: uses HTTPS, 3 host digit(s), TLD=.org |
| 5 | `https://www.stills.com.au` | `0.001` | Yes | 0 | 1 | 0 | 0 | `.com.au` | Phishing URL looked homepage-like: uses HTTPS, TLD=.com.au |
| 6 | `https://www.oivac.com` | `0.001` | Yes | 0 | 1 | 0 | 0 | `.com` | Phishing URL looked homepage-like: uses HTTPS, TLD=.com |
| 7 | `https://www.tinyurl.com` | `0.002` | Yes | 0 | 1 | 0 | 0 | `.com` | Phishing URL looked homepage-like: uses HTTPS, known shortener, TLD=.com |
| 8 | `https://www.faewood.com` | `0.002` | Yes | 0 | 1 | 0 | 0 | `.com` | Phishing URL looked homepage-like: uses HTTPS, TLD=.com |
| 9 | `https://www.marketingtechnologies.es` | `0.002` | Yes | 0 | 1 | 0 | 0 | `.es` | Phishing URL looked homepage-like: uses HTTPS, TLD=.es |
| 10 | `https://www.omf-au.com` | `0.002` | Yes | 0 | 1 | 1 | 0 | `.com` | Phishing URL looked homepage-like: uses HTTPS, 1 host hyphen(s), TLD=.com |
| 11 | `https://www.eassal.net` | `0.002` | Yes | 0 | 1 | 0 | 0 | `.net` | Phishing URL looked homepage-like: uses HTTPS, TLD=.net |
| 12 | `https://www.gimsblog.com` | `0.002` | Yes | 0 | 1 | 0 | 0 | `.com` | Phishing URL looked homepage-like: uses HTTPS, TLD=.com |

---

## 4. Root-Cause Insights Driving Day 5 Feature & Model Improvements

1. **Missed Phishing (FNs) look just like legitimate homepages:** Most false negatives are HTTPS, bare-root (`0` path segments), `.com`/common-TLD domains with zero sensitive keywords. Without lexical richness features (digit/letter ratios, vowel/consonant patterns, character diversity, brand/TLD signals, `www.` prefix bias awareness), a shallow baseline cannot easily distinguish clean-looking phishing domains from legitimate sites.
2. **Flagged Benign (FPs) trigger structural outliers:** Benign sites with multi-part subdomains, hyphens, digits, or rare/country TLDs get falsely penalized.
3. **Important Honesty Note (Dataset Distribution):** Because PhiUSIIL has strong `uses_https` and bare-root-homepage bias, in-distribution metrics on PhiUSIIL can look near-perfect even when real-world deep-linked URLs cause errors. Day 5 explicitly tracks **both** held-out validation/test metrics **and** a realistic synthetic sanity-check suite covering deep-linked benign URLs and phishing patterns.
