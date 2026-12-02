<div align="center">

# 🩺 NoShow Radar

### An open-source patient no-show prediction kit — predict the empty slot at *booking time*, not at the empty chair.

**One of the [Industry AI Kits](https://github.com/orgs/Kaamchor-Solutions/repositories) by [Kaamchor Solutions](https://github.com/Kaamchor-Solutions)** · Healthcare domain

![CI](https://github.com/Kaamchor-Solutions/patient-noshow-predictor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Tests](https://img.shields.io/badge/tests-18%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![PRs](https://img.shields.io/badge/PRs-welcome-ff69b4)

[What's inside](#-what-has-been-built) · [Architecture](#%EF%B8%8F-architecture) · [Quickstart](#-quickstart) · [Results](#-results--fairness-audit) · [What you can build with it](#-what-you-can-build-with-this) · [Roadmap](#-roadmap--future-scope)

</div>

---

## 💡 Why this exists

Patient no-shows are the quiet tax on healthcare: roughly **one in four appointments worldwide is missed**, wasting clinician hours, lengthening waitlists, and delaying care for everyone behind the empty slot. The research is clear that no-shows are *predictable* — yet most clinics still react with a flat SMS reminder sent to everyone.

**NoShow Radar is the missing starter project.** A complete, runnable, honest reference implementation that:

- ✅ **Requires zero patient data.** A synthetic clinic generator simulates a patient population and a 90-day appointment book with behaviour grounded in the published no-show literature — so you can fork it, run it, and demo it publicly.
- ✅ **Predicts at the moment it matters: booking time.** Features use only what a front-desk system knows when the slot is booked (lead time, reminders planned, patient history, distance). No post-hoc information ever leaks into the features — enforced by a test.
- ✅ **Returns decisions, not just probabilities.** The API maps each prediction to a concrete intervention: standard reminder → confirmation call → telehealth offer / overbooking.
- ✅ **Audits itself.** Every run produces a **fairness report** (ranking quality per insurance type and age band) and a **calibration table** (predicted vs observed rates), because a model that's accurate on average can still be quietly unfair or badly calibrated.

> ⚠️ **Honesty note:** metrics below are measured on synthetic data whose signal is tuned so the *theoretical best possible* AUC is ≈ 0.75 — the upper end of published real-world no-show models. Real deployments land in the 0.65–0.80 range; what transfers is the harness around the model.

## 🧠 What has been built

| Component | Description |
|---|---|
| `noshow/data_generator.py` | Deterministic synthetic clinic: ~1,200 patients, 90-day appointment book, no-shows driven by lead time, reminders, prior history, age, insurance, distance, weekday and time of day |
| `noshow/features.py` | Booking-time feature matrix (numeric + one-hot) with a label-leakage guard: `no_show`, IDs and timestamps can never enter the feature set |
| `noshow/train.py` | Trains and compares **Logistic Regression** vs **Hist Gradient Boosting** on a *time-based* split (early bookings train, late bookings test), picks the best, and writes a model bundle + `metrics.json` with calibration and fairness sections |
| `noshow/serve.py` | FastAPI scheduling API: `/predict` returns a no-show probability, a risk tier and a recommended front-desk action; `/metadata` exposes the full evaluation report |
| `tests/` + CI | 18 pytest cases across data, features, training, fairness and API; GitHub Actions matrix on Python 3.10 → 3.13 |

**Measured results** (4,751 synthetic appointments · 28.8% no-show rate · trained on bookings made before Aug 1, tested on bookings after — full report in [`artifacts/metrics.json`](artifacts/metrics.json) after a run):

| Model | ROC-AUC | PR-AUC | Brier ↓ | Precision | Recall |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **0.713** | **0.470** | **0.167** | **0.430** | **0.485** |
| Hist Gradient Boosting | 0.670 | 0.426 | 0.181 | 0.417 | 0.389 |

Calibration (predicted vs observed no-show rate by probability decile) tracks the diagonal almost perfectly:

| Predicted | 0.04 | 0.08 | 0.12 | 0.15 | 0.18 | 0.22 | 0.28 | 0.34 | 0.43 | 0.60 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Observed** | 0.07 | 0.09 | 0.17 | 0.15 | 0.24 | 0.18 | 0.31 | 0.33 | 0.41 | 0.57 |

Top drivers (permutation importance): `sms_reminders`, `prior_noshow_rate`, `age`, `insurance_self_pay`, `lead_days` — matching the no-show literature.

**Fairness audit** (same model, sliced): ranking quality stays within a **0.066 AUC gap across insurance types** and a **0.127 gap across age bands** — measured on every run instead of assumed.

## ⚙️ Architecture

```mermaid
flowchart LR
    A["🧪 Synthetic clinic<br/>1,200 patients · 90 days"] --> B["🔧 Booking-time features<br/>lead · reminders · history"]
    B --> C{"⚖️ Train & compare<br/>(time-based split)"}
    C --> D["Logistic Regression"]
    C --> E["Hist Gradient Boosting"]
    D & E --> F["🥇 Best model<br/>+ F1 threshold"]
    F --> G[("📦 artifacts/<br/>model.joblib · metrics.json")]
    F -.-> H["🪞 Fairness report<br/>insurance × age band"]
    G --> I["🚀 FastAPI<br/>/predict · /health · /metadata"]
    I --> J{"🎯 Risk tier"}
    J -->|"low"| K["Standard SMS"]
    J -->|"medium"| L["Confirmation call<br/>48h before"]
    J -->|"high"| M["Telehealth offer /<br/>overbook the slot"]
```

The split is **temporal by booking date**: the model never trains on bookings made after the ones it is evaluated on — the discipline most no-show notebooks skip.

## 🚀 Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/Kaamchor-Solutions/patient-noshow-predictor.git
cd patient-noshow-predictor

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install -r requirements.txt -r requirements-dev.txt

python -m noshow.train               # generate → features → train → fairness → save (~1 min)
uvicorn noshow.serve:app --reload
```

Call the API the way a front-desk system would at booking time — a 28-year-old self-pay patient, 31 km away, booking 41 days out for a Monday 4 PM slot, no reminders planned, and a 55% historical no-show rate:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 28, "insurance": "self_pay", "distance_km": 31.5,
  "lead_days": 41, "hour": 16, "weekday": "Monday",
  "sms_reminders": 0, "prior_noshow_rate": 0.55,
  "prior_appointments": 8, "reschedule_count": 2, "chronic_condition": 0 }'
```

Real response from this repo's model:

```json
{
  "noshow_probability": 0.9757,
  "risk_tier": "high",
  "recommended_action": "require 24h confirmation, offer telehealth switch, or plan for overbooking",
  "model": "logistic_regression",
  "threshold": 0.3132
}
```

… versus a 67-year-old private-insurance regular booking Tuesday 9 AM with two reminders planned → `{"noshow_probability": 0.0112, "risk_tier": "low", "recommended_action": "standard SMS reminder is sufficient", …}` ✅

Interactive API docs are generated automatically at **http://localhost:8000/docs**.

<details>
<summary><b>More ways to run it</b></summary>

```bash
# Explore the dataset on its own
python -m noshow.data_generator --patients 2000 --days 120 --out data/appointments.csv

# Tiny smoke run (seconds)
python -m noshow.train --quick

# Run the test suite
pytest -q

# Ship the API in a container (mount the artifacts you trained locally)
docker build -t noshow-radar .
docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" noshow-radar
```

</details>

## 📁 Project structure

```
patient-noshow-predictor/
├── noshow/
│   ├── config.py           # domain vocabulary, risk tiers, interventions
│   ├── data_generator.py   # synthetic patients + appointments + outcomes
│   ├── features.py         # booking-time feature matrix (leakage-guarded)
│   ├── train.py            # train → compare → fairness audit → persist
│   └── serve.py            # FastAPI scheduling API
├── tests/                  # 18 tests: data, features, training, fairness, API
├── artifacts/              # generated: model.joblib + metrics.json (gitignored)
├── data/                   # generated: appointments.csv (gitignored)
├── Dockerfile
└── .github/workflows/ci.yml
```

## 🔧 Configuration reference

| Knob | Where | Default | Meaning |
|---|---|---|---|
| `--patients`, `--days` | `train.py`, `data_generator.py` | 1200 / 90 | Clinic size and scheduling window |
| `RISK_TIERS` | `config.py` | 0.15 / 0.35 | Probability → low/medium/high tiering |
| `RECOMMENDED_ACTIONS` | `config.py` | SMS → call → telehealth/overbook | Intervention per tier — wire to your workflow |
| `AGE_BANDS` | `config.py` | 18-35 / 36-55 / 56-70 / 71+ | Slices used in the fairness report |
| `NOSHOW_MODEL` | env var | `artifacts/model.joblib` | Model location for the API |
| `--seed` | both | 42 | Everything is deterministic for a fixed seed |

## 🧭 What YOU can build with this

**If you run or build for a clinic / hospital**
- Replace the generator with your scheduling export (same schema) and get a calibrated baseline model plus a fairness audit on your own population — without any data leaving your infrastructure.
- Build an **overbooking optimizer** on top: `/predict` gives per-slot no-show probabilities; the simulator (roadmap v0.2) turns them into how many slots to double-book per clinic session.
- Trigger tier-based outreach: low → SMS, medium → WhatsApp/call, high → telehealth conversion offer. Each tier already carries a recommended action.

**If you're a student or educator**
- It's a complete healthcare-analytics case study: temporal validation, probability calibration (why "78% predicted / 58% actual" happens when you naively re-weight classes), and ML fairness as a *report you ship*, not a slide.
- Break it on purpose: drop the leakage guard in `features.py`, add `scheduled_for`-derived features, and watch the metrics lie to you.

**If you're a researcher / ML engineer**
- Swap in uplift modeling to answer the causal question the whole system hangs on: *does the extra reminder actually cause fewer no-shows?*
- Add conformal prediction for guaranteed-coverage risk tiers, or survival models for *when* cancellations happen, not just *whether*.

**If you're an agency or consultant**
- Use it as the 30-minute demo that wins the healthcare-ops discovery call: run Quickstart live, show `/docs` and the fairness report, then talk adaptation.

## 🗺️ Roadmap / Future scope

- [ ] **v0.2 — Overbooking simulator**: consume per-slot probabilities, recommend double-booking counts, simulate recovered revenue vs wait-time cost
- [ ] **v0.2 — Front-desk UI**: Streamlit dashboard with today's risk-ranked schedule
- [ ] **v0.2 — Reminder orchestrator**: webhook out of `/predict` into SMS/WhatsApp providers per tier
- [ ] **v0.3 — Real-data connector**: loaders for public no-show datasets behind the same feature contract
- [ ] **v0.3 — Uplift / causal module**: randomized-reminder experiment design and uplift modeling
- [ ] **v0.3 — Conformal risk tiers**: distribution-free coverage guarantees on the tiers
- [ ] **v0.4 — Cancellation timing**: survival analysis for *when* cancellations happen (rebooking lead time matters)
- [ ] **v1.0 — Multi-site deployment guide**: per-clinic calibration, monitoring, and a privacy checklist

Have an idea? [Open an issue](https://github.com/Kaamchor-Solutions/patient-noshow-predictor/issues) — the roadmap is meant to be pulled by users.

## 🤝 Contributing

PRs are welcome. The bar: `pytest -q` stays green, new behaviour ships with a test, and the README stays honest (no metric without a reproducible command behind it). Good first issues: roadmap items marked v0.2.

## Who builds this

Built by [Kaamchor](https://bekaamchor.com/?utm_source=github&utm_medium=readme&utm_campaign=patient-noshow-predictor),
a small team that connects the tools a business already uses to AI, with a person keeping the
final say. If this looks like a problem you have,
[book a free 30-minute call](https://bekaamchor.com/contact?utm_source=github&utm_medium=readme&utm_campaign=patient-noshow-predictor)
or write to [hello@bekaamchor.com](mailto:hello@bekaamchor.com).
More: [demos](https://github.com/Kaamchor-Solutions/demos) ·
[all Kaamchor repos](https://github.com/Kaamchor-Solutions).

## 📜 License

[MIT](LICENSE) — use it commercially, fork it, teach with it.

---

<div align="center">

**NoShow Radar** is part of the **Industry AI Kits** — a series of open, production-shaped starter projects by [Kaamchor Solutions](https://github.com/Kaamchor-Solutions), one per industry:

🛡️ [fin-sentinel](https://github.com/Kaamchor-Solutions/fin-sentinel) (finance) · 🩺 [patient-noshow-predictor](https://github.com/Kaamchor-Solutions/patient-noshow-predictor) (healthcare) · 🛒 retail · 🚚 logistics · 🏗️ construction · 🏭 manufacturing · ⚡ energy · 🌾 agriculture · 🎓 education · 🧑‍💼 HR · 📋 insurance · 🏠 real estate — *more shipping soon*

*We build AI for real industries. If your organisation needs this kit adapted to your data, [talk to us](https://bekaamchor.com/contact?utm_source=github&utm_medium=readme&utm_campaign=patient-noshow-predictor).*

</div>
