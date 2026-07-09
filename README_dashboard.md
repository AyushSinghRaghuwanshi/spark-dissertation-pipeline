# SPARK Energy Operations Co-Pilot — Dashboard README

## Interface

The dashboard has a responsive engineer-facing interface with evidence cards, recommendation traceability, note-source transparency, and technical audit expanders. It uses a light industrial theme with hover-polished cards and responsive layouts that adapt to laptop, tablet and narrow-screen widths. The UI is read-only and does not change notebook outputs or model results.

## Purpose

`app_energy_copilot.py` is an **engineer-facing, read-only operational replay
dashboard** for the SPARK 2024 multi-machine energy pipeline
(NB01 → NB02 → NB03 → NB05 → NB04 → NB06).

It replays held-out 2024 test-period alerts using **real notebook outputs**
(CSV / JSON / MD / TXT). It does not retrain anything, does not generate fake
data, does not write or overwrite any pipeline file, and is not connected to
plant systems.

Design principle: the main tabs use **operational language** (alert status,
risk level, load forecast, equipment to review, recommended checks, engineer
handover note). Modelling terminology (algorithm names, evaluation metrics,
attribution methods) appears only in the **Technical Audit** tab, which
exists for dissertation and examiner review.

Dissertation framing it supports:

> "ML predicts and extracts evidence; AI interprets evidence and supports
> engineering investigation."

The notebooks provide the prediction and evidence layer; the dashboard
provides the decision-support layer: alert states, ranked equipment review
cards with plain-language reasons and suggested checks, what-if planning
estimates, and an AI-assisted engineer handover note.

## Using optional local LLM

The dashboard uses the **deterministic evidence-grounded fallback by default**.
To optionally rewrite the handover note with a local LLM, install and run
Ollama (local only — no cloud APIs):

```
ollama serve
ollama pull llama3.1:8b
ollama list
```

When the "Use local LLM" toggle is on, the dashboard checks
`http://localhost:11434/api/tags` and shows a **Local LLM status** panel with
the endpoint, whether it is reachable, the installed models, and the exact
reason if the LLM cannot be used (endpoint unreachable, model missing, timeout,
or generation error). If the model is unavailable or the generated output fails
validation, the dashboard serves the deterministic fallback. **Unvalidated LLM
output is never shown as the final note.** The dashboard remains read-only and
human-in-the-loop.

## Handover note source transparency

Engineer handover notes may be produced by the deterministic evidence-grounded
fallback (default) or by an optional local LLM. After each note is generated the
dashboard shows a **Note Generation Source** panel reporting the final note
source, whether the local LLM was requested/attempted, the validation status,
and the fallback reason (if any). An unvalidated local LLM note is never served
as the final note — the dashboard fails safe to the deterministic fallback. The
provenance metadata is also surfaced under Technical Audit → "Handover Note
Provenance". The dashboard remains read-only and human-in-the-loop.

## Transparency additions

The dashboard surfaces the latest NB06/NB04 transparency layers so that
recommendations are evidence-backed, not unexplained advice:

- **Evidence Readiness Score** — a transparent 0-100 score (review readiness,
  not diagnostic confidence) shown on the Operations Overview and in Alert
  Review, with weights documented in the Technical Audit tab.
- **Decision-Support Ablation** — what each layer (risk only / risk +
  explainability / full evidence-backed support) adds, in the Technical Audit
  tab.
- **Evidence-Backed Recommendation Trace** — every equipment recommendation
  shows its recommendation, evidence basis, why it is recommended, and its
  limitation (Equipment Review expanders and the Technical Audit trace table).
- **Guardrail Reliability Evaluation** — an Evidence and Safety Trace panel
  below the handover note, plus the controlled error-injection results in the
  Technical Audit tab.

The dashboard is read-only and supports human engineering review. It does not
perform automatic diagnosis, plant control, or confirmed root-cause
identification, and all new file loads degrade gracefully when an output is
missing.

## How to run

```bash
pip install streamlit plotly pandas numpy
streamlit run app_energy_copilot.py
```

Run from the repository root (the folder containing `outputs/`). Python 3.10+
recommended. **No LLM or network access is required** — see "Handover note
and the optional local LLM" below.

## Tabs

1. **Operations Overview** — control-room style summary: alert status
   (Normal / Watch / Action), next-60-minute risk, recent load, operational
   threshold, replay outcome, and the top three equipment items to review.
2. **Alert Review** — event replay: select an alert (highest risk, confirmed
   event, high-risk non-event, or manual timestamp); shows a plain
   interpretation line, the risk timeline with Watch/Action levels, and the
   30-minute load forecast with its expected range and threshold line.
3. **Equipment Review** — ranked equipment cards from the pipeline's
   evidence triangulation: investigation priority, evidence strength, why
   the equipment is flagged (plain language), suggested checks, and a
   limitation note. Technical values sit in a collapsed
   "Supporting evidence" expander per card.
4. **What-if Review** — estimated observed-load change under an assumed
   0–20% adjustment, using 2024 mean equipment power. Planning estimate
   only; explicitly not a causal intervention estimate.
5. **Engineer Handover Note** — AI-assisted note generated from the selected
   event evidence. Note types: shift handover, maintenance review, energy
   manager summary, alert explanation. Downloadable as .txt.
6. **Technical Audit** — dissertation/examiner detail: model comparison
   (PR-AUC/ROC-AUC), forecast metrics, ablation, full triangulation table
   including SHAP columns, power-share attribution, NB06 guardrail
   validation, prompt audit, source-file status, and known limitations.

## Handover note and the optional local LLM

The Engineer Handover Note is where the AI-assisted layer is visible. The
LLM is **optional** and acts purely as a **constrained evidence-to-text
generator** — never an open chatbot.

How it works:

1. `build_llm_evidence_packet(...)` assembles a compact, structured packet
   from values already loaded from the notebook outputs: event timestamp,
   alert status, next-60-min risk, held-out outcome, operational threshold,
   recent load, top equipment candidates with priority/evidence strength/
   suggested checks, the what-if assumption, and limitations. Missing values
   are marked "not available in the replay outputs" so nothing can be
   invented.
2. `build_grounded_llm_prompt(...)` wraps the packet in strict rules: use
   only the packet, do not invent or infer, no causal or defect claims, no
   restricted terms, fixed section format, include limitations.
3. `generate_handover_note_with_optional_llm(...)`:
   - `USE_LOCAL_LLM = False` (default) → deterministic template.
   - `USE_LOCAL_LLM = True` (or sidebar toggle) → calls a **local Ollama**
     instance (`OLLAMA_MODEL`, default `llama3.1:8b`; `LLM_TIMEOUT_SECONDS`
     = 20). **No cloud APIs.** If Ollama is unavailable, times out, or
     returns nothing, the deterministic fallback is used and the app keeps
     running.
4. `validate_handover_note(...)` checks every generated note for restricted
   causal wording (caused, responsible for, faulty, failed, defective, root
   cause) and for the required sections (status, what happened, equipment to
   review, recommended checks, limitations). If validation does not pass,
   the LLM output is **discarded** and the deterministic note is shown with
   the label "guardrail fallback".

The note source is always shown ("local LLM", "deterministic fallback", or
"guardrail fallback"), and the evidence packet plus the exact grounded
prompt for the last note are auditable in the Technical Audit tab.

Why a deterministic fallback: it kee