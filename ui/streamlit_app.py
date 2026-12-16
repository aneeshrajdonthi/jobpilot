"""Streamlit UI for JobPilot: async JD matching, progress polling, and application tracking."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import httpx
import streamlit as st

from jobpilot.schemas import ApplicationStatus, ResumeVariant

logger = logging.getLogger("jobpilot.ui")

DEFAULT_API_URL = os.environ.get("JOBPILOT_API_URL", "http://127.0.0.1:8000")

STEP_LABELS: dict[str, str] = {
    "queued": "Queued...",
    "parse": "Step 1/4: Parsing job description...",
    "retrieve": "Step 2/4: Retrieving matching profile chunks...",
    "score": "Step 3/4: Scoring candidate fit...",
    "tailor": "Step 4/4: Drafting grounded bullets & outreach...",
    "done": "Completed!",
    "failed": "Failed",
}


def _api_request(
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> Any:
    """Execute an HTTP request against the FastAPI backend."""
    with httpx.Client(timeout=timeout) as client:
        resp = client.request(method, url, json=json_body, params=params)
        resp.raise_for_status()
        return resp.json()


def _render_match_result(detail: dict[str, Any]) -> None:
    """Display parsed JD, fit score, matched/missing skills, bullets, and timings."""
    parsed = detail["parsed_jd"]
    fit = detail["fit_result"]
    tailored = detail["tailored_output"]
    timings: dict[str, float] = detail.get("step_timings", {})

    col_score, col_det, col_llm, col_time = st.columns(4)
    col_score.metric("Overall Fit Score", f"{fit['score']:.1f} / 100")
    col_det.metric("Deterministic Score", f"{fit.get('deterministic_score') or 0.0:.1f}")
    col_llm.metric("LLM Judgement", f"{fit.get('llm_score') or 0.0:.1f}")
    total_sec = timings.get("total_ms", 0.0) / 1000.0
    col_time.metric("Total Time", f"{total_sec:.1f}s")

    st.caption(
        f"Role: **{parsed['title']}** at **{parsed['company']}** "
        f"| Level: `{parsed['experience_level']}` | Location: `{parsed['location']}` "
        f"| Backend: `{detail['backend_used']}/{detail['model_used']}`"
    )
    if timings:
        timing_str = " | ".join(
            f"{k.replace('_ms', '')}: {v / 1000:.2f}s" for k, v in timings.items()
        )
        st.caption(f"Step timings: {timing_str}")

    col_match, col_miss = st.columns(2)
    with col_match:
        st.subheader("Matched Skills")
        st.write(", ".join(fit["matched_skills"]) if fit["matched_skills"] else "None")
    with col_miss:
        st.subheader("Missing Skills")
        st.write(", ".join(fit["missing_skills"]) if fit["missing_skills"] else "None")

    st.subheader("Reasoning")
    st.info(fit["reasoning"])

    st.subheader("Tailored Résumé Bullets")
    for bullet in tailored["bullets"]:
        st.markdown(f"- **[{bullet['source_chunk_id']}]** {bullet['text']}")

    outreach = tailored["outreach_message"]
    word_count = len(outreach.split())
    st.subheader(f"Outreach Message ({word_count} words)")
    st.text_area("Outreach Draft", value=outreach, height=130, key="outreach_preview")

    with st.expander("Retrieved Profile Chunks"):
        for chunk in detail.get("retrieved_chunks", []):
            st.markdown(
                f"**{chunk['chunk_id']}** ({chunk['section']} — similarity `{chunk['score']:.3f}`)"
            )
            st.text(chunk["content"])


def _render_analyze_tab(api_url: str) -> None:
    """Render Tab 1: JD submission, async polling progress bar, and Save to Tracker."""
    st.header("Analyze & Match Job Description")

    input_mode = st.radio("Input Mode", ["Paste JD Text", "Job URL"], horizontal=True)
    jd_url = ""
    jd_text = ""
    if input_mode == "Paste JD Text":
        jd_text = st.text_area(
            "Job Description Text",
            height=220,
            placeholder="Paste the full job description here...",
        )
    else:
        jd_url = st.text_input("Job Posting URL", placeholder="https://...")

    c1, c2, c3 = st.columns(3)
    backend = c1.selectbox("Backend", ["openjarvis", "ollama", "router", "cloud"], index=0)
    model = c2.text_input("Model Override (optional)", value="")
    top_k = int(c3.slider("Top-K Chunks", min_value=1, max_value=15, value=7))

    if st.button("Analyze & Match", type="primary"):
        ingest_payload: dict[str, Any] = {}
        if input_mode == "Job URL":
            if not jd_url.strip():
                st.error("Please enter a job posting URL.")
                return
            ingest_payload["url"] = jd_url.strip()
        else:
            if not jd_text.strip():
                st.error("Please paste job description text.")
                return
            ingest_payload["raw_text"] = jd_text.strip()

        try:
            job_resp = _api_request("POST", f"{api_url}/jobs", json_body=ingest_payload)
            match_req = {
                "backend": backend,
                "model": model.strip() or None,
                "top_k": top_k,
            }
            task_resp = _api_request(
                "POST",
                f"{api_url}/jobs/{job_resp['id']}/match",
                json_body=match_req,
            )
        except httpx.HTTPError as exc:
            st.error(f"API error starting match: {exc}")
            return

        task_id = task_resp["task_id"]
        progress_bar = st.progress(0, text="Queued...")
        status_placeholder = st.empty()

        while True:
            try:
                task_state = _api_request("GET", f"{api_url}/tasks/{task_id}")
            except httpx.HTTPError as exc:
                st.error(f"Error polling task {task_id}: {exc}")
                return

            pct = int(task_state.get("progress_pct", 0))
            step = str(task_state.get("current_step", "queued"))
            label = STEP_LABELS.get(step, step)
            progress_bar.progress(pct, text=f"{label} ({pct}%)")

            timings = task_state.get("step_timings") or {}
            if timings:
                status_placeholder.caption(
                    "Completed steps: "
                    + ", ".join(f"{k}: {v:.0f}ms" for k, v in timings.items())
                )

            if task_state["status"] == "completed":
                st.session_state["last_match"] = task_state["result"]
                st.session_state["last_job_url"] = jd_url.strip() or None
                break
            if task_state["status"] == "failed":
                st.error(f"Match task failed: {task_state.get('error_message')}")
                return
            time.sleep(0.75)

    last_match = st.session_state.get("last_match")
    if last_match:
        st.divider()
        _render_match_result(last_match)

        st.divider()
        st.subheader("Save to Application Tracker")
        with st.form("save_application_form"):
            f1, f2 = st.columns(2)
            company = f1.text_input("Company", value=last_match["parsed_jd"]["company"])
            title = f2.text_input("Title", value=last_match["parsed_jd"]["title"])

            f3, f4 = st.columns(2)
            app_status = f3.selectbox(
                "Status",
                [s.value for s in ApplicationStatus],
                index=0,
            )
            variant = f4.selectbox(
                "Resume Variant",
                [v.value for v in ResumeVariant],
                index=0,
            )
            url_val = st.text_input(
                "Job URL",
                value=st.session_state.get("last_job_url") or "",
            )
            notes = st.text_area("Notes", value="", height=80)
            submitted = st.form_submit_button("Save Application")

            if submitted:
                payload = {
                    "job_id": last_match["job_id"],
                    "match_id": last_match["id"],
                    "company": company.strip() or "Unknown",
                    "title": title.strip() or "Unknown",
                    "job_url": url_val.strip() or None,
                    "status": app_status,
                    "resume_variant": variant,
                    "fit_score": last_match["fit_result"]["score"],
                    "notes": notes.strip(),
                }
                try:
                    saved = _api_request("POST", f"{api_url}/applications", json_body=payload)
                    st.success(f"Saved application #{saved['id']} ({saved['title']}).")
                except httpx.HTTPError as exc:
                    st.error(f"Failed to save application: {exc}")


def _render_tracker_tab(api_url: str) -> None:
    """Render Tab 2: Filterable, sortable Application Tracker with inline status updates."""
    st.header("Application Tracker")

    f1, f2, f3, f4 = st.columns(4)
    status_filter = f1.selectbox(
        "Filter Status",
        ["all", *[s.value for s in ApplicationStatus]],
    )
    variant_filter = f2.selectbox(
        "Filter Resume Variant",
        ["all", *[v.value for v in ResumeVariant]],
    )
    company_filter = f3.text_input("Company Contains", value="")
    title_filter = f4.text_input("Title Contains", value="")

    s1, s2 = st.columns(2)
    sort_by = s1.selectbox(
        "Sort By",
        ["created_at", "updated_at", "fit_score", "company", "title", "status"],
    )
    sort_order = s2.selectbox("Order", ["desc", "asc"])

    params: dict[str, Any] = {"sort_by": sort_by, "sort_order": sort_order}
    if status_filter != "all":
        params["status"] = status_filter
    if variant_filter != "all":
        params["resume_variant"] = variant_filter
    if company_filter.strip():
        params["company"] = company_filter.strip()
    if title_filter.strip():
        params["title"] = title_filter.strip()

    try:
        apps: list[dict[str, Any]] = _api_request("GET", f"{api_url}/applications", params=params)
    except httpx.HTTPError as exc:
        st.error(f"Failed to fetch applications: {exc}")
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total", len(apps))
    k2.metric("Saved", sum(1 for a in apps if a["status"] == "saved"))
    k3.metric("Applied", sum(1 for a in apps if a["status"] == "applied"))
    k4.metric("Interview", sum(1 for a in apps if a["status"] == "interview"))
    k5.metric("Offer", sum(1 for a in apps if a["status"] == "offer"))

    if not apps:
        st.info("No applications match the current filters.")
        return

    table_rows = [
        {
            "ID": a["id"],
            "Company": a["company"],
            "Title": a["title"],
            "Status": a["status"],
            "Resume Variant": a["resume_variant"],
            "Fit Score": a["fit_score"],
            "URL": a["job_url"] or "",
            "Notes": a["notes"],
            "Updated": a["updated_at"],
        }
        for a in apps
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.subheader("Update Application")
    app_by_id = {a["id"]: a for a in apps}
    selected_id = st.selectbox(
        "Select Application",
        list(app_by_id.keys()),
        format_func=lambda aid: f"#{aid} — {app_by_id[aid]['company']} | {app_by_id[aid]['title']}",
    )
    current = app_by_id[selected_id]
    with st.form("update_application_form"):
        u1, u2 = st.columns(2)
        statuses = [s.value for s in ApplicationStatus]
        variants = [v.value for v in ResumeVariant]
        new_status = u1.selectbox(
            "New Status",
            statuses,
            index=statuses.index(current["status"]),
        )
        new_variant = u2.selectbox(
            "New Resume Variant",
            variants,
            index=variants.index(current["resume_variant"]),
        )
        new_notes = st.text_area("Notes", value=current["notes"], height=80)
        if st.form_submit_button("Update Application"):
            try:
                _api_request(
                    "PATCH",
                    f"{api_url}/applications/{selected_id}",
                    json_body={
                        "status": new_status,
                        "resume_variant": new_variant,
                        "notes": new_notes.strip(),
                    },
                )
                st.success(f"Updated application #{selected_id}.")
                st.rerun()
            except httpx.HTTPError as exc:
                st.error(f"Update failed: {exc}")


def main() -> None:
    """Entrypoint for the JobPilot Streamlit web app."""
    st.set_page_config(page_title="JobPilot", layout="wide")
    st.title("JobPilot — Local-First AI Job-Matching Agent")

    with st.sidebar:
        st.header("Backend Connection")
        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL).rstrip("/")
        if st.button("Check Health") or "health_checked" not in st.session_state:
            st.session_state["health_checked"] = True
            try:
                health = _api_request("GET", f"{api_url}/health", timeout=5.0)
                st.success(
                    f"API: {health['status']} | DB: {health['database']} | "
                    f"Vectorstore: {'ready' if health['vectorstore_ready'] else 'missing'}"
                )
            except httpx.HTTPError as exc:
                st.warning(f"API unreachable at {api_url}: {exc}")

    tab_match, tab_tracker = st.tabs(["Analyze & Match JD", "Application Tracker"])
    with tab_match:
        _render_analyze_tab(api_url)
    with tab_tracker:
        _render_tracker_tab(api_url)


if __name__ == "__main__":
    main()
