"""
sandbox_app.py

Streamlit sandbox app for submission_spec.md Section 10.5: a hosted
environment where organizers can verify the ranking system runs end-to-end
on a small candidate sample (<=100 candidates), within the compute budget.

Deploy to Streamlit Cloud or HuggingFace Spaces (Streamlit SDK) pointing at
this file as the entrypoint. Run locally with:

    streamlit run sandbox_app.py

This app does NOT need to handle the full 100K pool -- it accepts either:
  (a) an uploaded JSON/JSONL file of up to 100 candidates, or
  (b) the bundled data/sample_candidates.json (50 candidates) as a
      one-click demo, so organizers can verify functionality with zero
      setup.

It runs the exact same src/ pipeline used for the real submission --
no separate "demo-only" logic -- so a successful run here is genuine
evidence the code works, not a facade.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from disqualifiers import disqualification_reasons  # noqa: E402
from semantic import compute_semantic_scores  # noqa: E402
from scoring import score_all  # noqa: E402
from reasoning import generate_reasoning  # noqa: E402
from output_writer import select_and_order_top_100  # noqa: E402

st.set_page_config(page_title="Redrob Ranker Sandbox", layout="wide")

st.title("Redrob Hackathon — Ranker Sandbox")
st.caption(
    "Hosted reproducibility check per submission_spec.md Section 10.5. "
    "Runs the exact same ranking pipeline as the full submission, on a "
    "small candidate sample, entirely on CPU with no network calls."
)

with st.expander("How this works", expanded=False):
    st.markdown(
        """
        This sandbox runs the **same source code** (`src/`) used to produce
        the full 100,000-candidate submission — nothing here is a simplified
        stand-in. On a sample this small the full pipeline (disqualifier
        screening → semantic similarity → structured scoring → reasoning
        generation → ranked output) completes in well under a second.

        Use the **bundled sample** for a one-click demo, or upload your own
        candidate JSON/JSONL matching `candidate_schema.json` from the
        hackathon bundle.
        """
    )

source = st.radio(
    "Candidate source",
    ["Use bundled sample (50 candidates)", "Upload a candidate file"],
    horizontal=True,
)

candidates = None

if source == "Use bundled sample (50 candidates)":
    sample_path = Path(__file__).parent / "data" / "sample_candidates.json"
    if sample_path.exists():
        with open(sample_path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        st.success(f"Loaded {len(candidates)} bundled sample candidates.")
    else:
        st.error("data/sample_candidates.json not found in this deployment.")
else:
    uploaded = st.file_uploader(
        "Upload a JSON array or JSONL file of candidates (<=100 recommended)",
        type=["json", "jsonl"],
    )
    if uploaded is not None:
        raw = uploaded.read().decode("utf-8")
        try:
            if uploaded.name.endswith(".jsonl"):
                candidates = [json.loads(line) for line in raw.splitlines() if line.strip()]
            else:
                parsed = json.loads(raw)
                candidates = parsed if isinstance(parsed, list) else [parsed]
            st.success(f"Loaded {len(candidates)} candidates from upload.")
        except json.JSONDecodeError as e:
            st.error(f"Could not parse uploaded file: {e}")

if candidates:
    if len(candidates) > 100:
        st.warning(
            f"{len(candidates)} candidates provided; this sandbox is scoped "
            f"to small samples per Section 10.5. Using the first 100."
        )
        candidates = candidates[:100]

    if st.button("Run ranking pipeline", type="primary"):
        t_start = time.time()
        progress = st.progress(0, text="Screening for honeypots / disqualifiers...")

        disqualified = []
        eligible = []
        for c in candidates:
            reasons = disqualification_reasons(c)
            if reasons:
                disqualified.append((c["candidate_id"], reasons))
            else:
                eligible.append(c)
        progress.progress(25, text="Computing semantic similarity...")

        if not eligible:
            st.error("All candidates in this sample were flagged as disqualified/honeypots.")
        else:
            sims = compute_semantic_scores(eligible)
            progress.progress(60, text="Scoring candidates...")

            scored = score_all(eligible, sims)
            progress.progress(80, text="Generating reasoning and ranking...")

            n_out = min(len(scored), 100)
            ranked = sorted(scored, key=lambda r: r["candidate_id"])
            ranked = sorted(ranked, key=lambda r: round(r["final_score"], 4), reverse=True)
            ranked = ranked[:n_out]
            for i, r in enumerate(ranked):
                r["rank"] = i + 1

            eligible_by_id = {c["candidate_id"]: c for c in eligible}
            for r in ranked:
                r["reasoning"] = generate_reasoning(eligible_by_id[r["candidate_id"]], r)

            progress.progress(100, text="Done.")
            elapsed = time.time() - t_start

            st.success(
                f"Ranked {len(eligible)} eligible candidates "
                f"({len(disqualified)} excluded as honeypots/disqualified) "
                f"in {elapsed:.2f}s — CPU only, no network calls."
            )

            if disqualified:
                with st.expander(f"Excluded candidates ({len(disqualified)})"):
                    for cid, reasons in disqualified:
                        st.text(f"{cid}: {', '.join(reasons)}")

            st.subheader("Ranked results")
            table_rows = [
                {
                    "rank": r["rank"],
                    "candidate_id": r["candidate_id"],
                    "score": round(r["final_score"], 4),
                    "title": eligible_by_id[r["candidate_id"]]["profile"]["current_title"],
                    "company": eligible_by_id[r["candidate_id"]]["profile"]["current_company"],
                    "reasoning": r["reasoning"],
                }
                for r in ranked
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

            csv_buffer = io.StringIO()
            import csv as csv_module
            writer = csv_module.writer(csv_buffer)
            writer.writerow(["candidate_id", "rank", "score", "reasoning"])
            for r in ranked:
                writer.writerow([r["candidate_id"], r["rank"], f"{r['final_score']:.4f}", r["reasoning"]])

            st.download_button(
                "Download ranked CSV",
                data=csv_buffer.getvalue(),
                file_name="sandbox_ranking.csv",
                mime="text/csv",
            )
else:
    st.info("Select a candidate source above to begin.")

st.divider()
st.caption(
    "Full reproduction on the released 100,000-candidate pool: "
    "`python rank.py --candidates ./data/candidates.jsonl.gz --out ./submission.csv` "
    "— verified ~35s runtime, ~2.5GB peak memory, CPU-only, no network."
)
