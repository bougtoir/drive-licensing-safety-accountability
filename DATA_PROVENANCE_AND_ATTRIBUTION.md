# Data Provenance, Licensing, Access Routes, and Analytical Limitations

## 1. Immutable Derived Empirical Aggregate Inputs (`data/derived_empirical_inputs/`)

All 16 files in `data/derived_empirical_inputs/` are non-personal aggregate tables or synthetic/deterministic simulation summaries derived from official public sources. Exact byte sizes and SHA-256 checksums are locked in `config/derived_inputs_manifest.csv`.

| Source Group | Official Access Route | License / Terms | Raw Redistributed? | Key Limitations |
|---|---|---|---|---|
| **National Police Agency (NPA) Traffic Accident Open Data (2019–2025)** | https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html | Japan Public Data License 1.0 (PDL 1.0; attribution required) | No (download from official NPA portal) | Holder-stock denominator (not VKT-adjusted); age code `01` covers 0–24 yr; Party A is primary involved party in data coding, not legal fault. |
| **NPA Driver License Statistics & Police White Paper Table 5-27 (2019–2025)** | https://www.npa.go.jp/publications/statistics/koutsuu/menkyo.html and https://www.npa.go.jp/hakusyo/r08/data.html (`cc5z00270.csv`) | Japan PDL 1.0 (attribution required) | No | Age <75 × 18 trigger violations are absent from public open data. |
| **47 Prefectural Police Driving-School Disclosures** | Official HTTPS URLs listed in `config/pref47_official_urls.json` | Official public disclosures; derived non-personal aggregate counts/rates with attribution | No | Ecological case-mix-unadjusted rates; dispersion is an audit screen, not causal fault; 3 prefectures returned strict-TLS `ACCESS_ERROR` during snapshot acquisition (recorded in `config/pref47_frozen_status.json`). |
| **CommonRoad 2020a Benchmark Scenarios** | https://gitlab.lrz.de/tum-cps/commonroad-scenarios (pinned commit `110e651b`) | BSD-3-Clause (Technical University of Munich) | No (fetch from official repository) | Non-reactive prerecorded traffic replay; deterministic fixed-corpus descriptive rates, not paired human-vs-ADS trials or IID deployment confidence bounds. |
| **UN R157-Inspired Deterministic Benchmark** | Generated locally by `src/gate1_r157_commonroad_benchmark.py` | MIT (original study code) | N/A (code-generated) | ALKS highway scope only; regulation-inspired stylized fixture, not an official UNECE conformity corpus. |

## 2. Unresolved Legacy Prefectural Cache Note

During historical raw snapshot curation, one superseded legacy file (`27_osaka_0544ca699a.html`, not referenced by active `config/pref47_official_urls.json`) could not be matched to any active URL hash tag in the registry. It is excluded from `analysis_required` raw inputs and explicitly documented as `UNRESOLVED_LEGACY_PREF_URL` rather than inventing a URL.

## 3. Private Materials Excluded from Public-Stage Candidate

- Raw third-party original files (`data/raw/`)
- Personal ORCID API cache and its manifest row
- Ancillary private/policy caches not required for computation
- Private author-review manuscripts, cover letters, declarations, internal logs, private PR links, nested old archives, and private Git history
