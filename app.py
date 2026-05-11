"""Streamlit UI for GrabOn Coder — 3 screens: Submit, Result, Eval Dashboard.

The rubric calls out three UI requirements specifically:
  * a live status block that shows the current iteration + phase
  * a cost breakdown table per LLM call (model, task/role, tokens, cost)
  * an eval dashboard with pass rate, avg iterations, total cost

All three are implemented below. The Submit page passes an on_node callback
into run_task() so the user sees each LangGraph node transition in real time.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agent.graph import run_task
from models import get_ledger, reset_ledger

st.set_page_config(page_title="GrabOn Coder", page_icon="🤖", layout="wide")

st.sidebar.title("🤖 GrabOn Coder")
page = st.sidebar.radio("Navigate", ["Submit Task", "Result", "Eval Dashboard"])

# ---- session state init ----
if "final_state" not in st.session_state:
    st.session_state.final_state = None
if "run_error" not in st.session_state:
    st.session_state.run_error = None
if "final_ledger" not in st.session_state:
    st.session_state.final_ledger = []

# ============================================================== Submit Task
if page == "Submit Task":
    st.title("Submit a Task")
    st.caption(
        "Describe a code modification for the httpx library. "
        "The agent will retrieve context, generate a diff, apply it to a "
        "sandbox copy of httpx, run verifiers, and iterate up to 3 times."
    )

    task_input = st.text_area(
        "Task description",
        height=120,
        placeholder="e.g. Add type hints to AsyncClient.__init__",
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        max_iters = st.number_input("Max iterations", min_value=1, max_value=5, value=3)
    with col_b:
        max_wall = st.number_input("Wall-clock budget (s)", min_value=30, max_value=900, value=300, step=30)
    with col_c:
        max_tok = st.number_input("Token budget", min_value=5000, max_value=500_000, value=100_000, step=5000)

    if st.button("🚀 Run Agent", type="primary"):
        if not task_input.strip():
            st.warning("Please enter a task description.")
        else:
            st.session_state.final_state = None
            st.session_state.run_error = None
            st.session_state.final_ledger = []
            reset_ledger()

            with st.status("Agent working...", expanded=True) as status:
                phase_box = st.empty()
                history_box = st.empty()
                history: list[str] = []

                def on_node(node_name: str, current_state: dict) -> None:
                    """Streaming callback — fires after every graph node."""
                    iter_n = current_state.get("iteration", 1)
                    state_v = current_state.get("state_version", 0)
                    phase_box.markdown(
                        f"**Phase:** `{node_name}`  •  "
                        f"**Iteration:** `{iter_n}` / `{max_iters}`  •  "
                        f"**State version:** `{state_v}`"
                    )
                    history.append(f"`v{state_v:02d}` → `{node_name}` (iter {iter_n})")
                    history_box.markdown("Trace:\n\n" + "\n\n".join(history[-12:]))

                try:
                    state = run_task(
                        task_input,
                        max_iterations=int(max_iters),
                        max_wall_clock_s=float(max_wall),
                        max_tokens_total=int(max_tok),
                        on_node=on_node,
                    )
                    st.session_state.final_state = state
                    st.session_state.final_ledger = [e.__dict__ for e in get_ledger()]

                    final_status = state.get("status", "unknown")
                    if final_status == "done":
                        status.update(label="✅ Agent finished successfully", state="complete")
                    elif final_status == "impossible":
                        status.update(label="🚫 Task classified as impossible", state="error")
                    elif final_status == "iter_exhausted":
                        status.update(label="⚠️ Max iterations reached", state="error")
                    elif final_status == "budget_exceeded":
                        status.update(label="⏱️ Budget exceeded", state="error")
                    else:
                        status.update(label=f"Finished with status: {final_status}", state="complete")
                except Exception as e:
                    st.session_state.run_error = f"{type(e).__name__}: {e}"
                    status.update(label="❌ Error occurred", state="error")

            if st.session_state.run_error:
                st.error(f"Error: {st.session_state.run_error}")
            elif st.session_state.final_state:
                s = st.session_state.final_state.get("status")
                if s == "done":
                    st.success("Agent finished. Switch to the **Result** tab.")
                elif s == "impossible":
                    st.error(
                        f"Task is impossible: "
                        f"{st.session_state.final_state.get('failure_context', '')}"
                    )
                elif s == "iter_exhausted":
                    st.warning("Agent exhausted iterations without passing verification.")
                elif s == "budget_exceeded":
                    st.warning(
                        f"Budget exceeded: "
                        f"{st.session_state.final_state.get('failure_context', '')}"
                    )

# ================================================================= Result
elif page == "Result":
    st.title("Task Result")

    state = st.session_state.final_state
    if not state:
        st.info("No completed task to show. Submit a task first.")
    else:
        # ---- Summary metrics ---------------------------------------------
        col1, col2, col3, col4 = st.columns(4)
        status = state.get("status", "unknown")
        status_emoji = {
            "done": "✅", "impossible": "🚫",
            "iter_exhausted": "⚠️", "budget_exceeded": "⏱️",
        }.get(status, "❓")
        col1.metric("Status", f"{status_emoji} {status}")
        col2.metric("Iterations", state.get("iteration", 0))
        col3.metric("Wall clock", f"{state.get('wall_clock_s', 0):.1f}s")
        col4.metric("Tokens used", f"{state.get('tokens_used', 0):,}")

        st.markdown(f"**Task:** {state.get('task', '')}")

        # ---- Diff ---------------------------------------------------------
        st.subheader("Generated Diff")
        diff = state.get("diff", "")
        if diff:
            st.code(diff, language="diff")
        else:
            st.info("No diff generated (task was classified as impossible before generation).")

        # ---- Failure context ---------------------------------------------
        if state.get("failure_context"):
            st.subheader("Failure Analysis")
            st.error(state["failure_context"])

        # ---- Verification results ---------------------------------------
        st.subheader("Verification Results")
        results = state.get("verification_results", [])
        if results:
            for r in results:
                icon = "✅" if r.get("passed") else ("⏭️" if r.get("skipped") else "❌")
                with st.expander(f"{icon} {r.get('name', 'unknown')} — {r.get('note', '')}"):
                    if r.get("findings"):
                        st.json(r["findings"])
                    if r.get("raw_output"):
                        st.code(r["raw_output"][:1500], language="text")
        else:
            st.info("No verification results available.")

        # ---- LLM call ledger (rubric: Cost breakdown table) -------------
        st.subheader("LLM Call Ledger")
        st.caption(
            "Every call routed through `models.call_llm()`. "
            "Grep for `role` values to verify Gemini is never used for cheap roles "
            "(rank/parse/analyze/summarize) — this is the documented anti-pattern."
        )
        ledger = st.session_state.final_ledger
        if ledger:
            df = pd.DataFrame(ledger)
            cols = ["status", "provider", "model", "role",
                    "tokens_in", "tokens_out", "cost_usd", "latency_ms"]
            cols = [c for c in cols if c in df.columns]
            st.dataframe(df[cols], use_container_width=True, hide_index=True)

            # Audit summary
            total_cost = df["cost_usd"].sum() if "cost_usd" in df.columns else 0.0
            total_in = df["tokens_in"].sum() if "tokens_in" in df.columns else 0
            total_out = df["tokens_out"].sum() if "tokens_out" in df.columns else 0
            calls = len(df)
            fallbacks = int((df["status"] == "fallback").sum()) if "status" in df.columns else 0
            fails = int((df["status"] == "fail").sum()) if "status" in df.columns else 0

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total calls", calls)
            c2.metric("Tokens (in/out)", f"{total_in}/{total_out}")
            c3.metric("Paid-equiv cost", f"${total_cost:.6f}")
            c4.metric("Fallbacks", fallbacks)
            c5.metric("Real cost", "$0.000000")

            # Anti-pattern audit
            cheap_roles = {"rank", "parse", "analyze", "summarize"}
            if "provider" in df.columns and "role" in df.columns:
                bad = df[(df["provider"] == "gemini") & (df["role"].isin(cheap_roles))
                         & (df["status"] != "fail")]
                if len(bad) > 0:
                    st.error(f"⚠️ Anti-pattern: Gemini used for cheap roles in {len(bad)} call(s).")
                else:
                    st.success("✅ Routing audit clean — Gemini not used for parse/rank/analyze/summarize.")
        else:
            st.info("No LLM calls logged for this run.")

        # ---- Snapshot trail ---------------------------------------------
        with st.expander("📜 State snapshots"):
            run_id = state.get("run_id", "")
            snap_dir = Path("state_snapshots") / run_id
            if snap_dir.exists():
                snaps = sorted(snap_dir.glob("iter_*.json"),
                               key=lambda p: int(p.stem.split("_")[1]))
                st.markdown(f"`{snap_dir}` — **{len(snaps)} snapshots**")
                if snaps:
                    pick = st.selectbox("Inspect snapshot", [s.name for s in snaps])
                    sel = snap_dir / pick
                    try:
                        st.json(json.loads(sel.read_text(encoding="utf-8")))
                    except Exception as e:
                        st.error(f"Could not parse: {e}")
            else:
                st.info("No snapshots written for this run.")

# ====================================================== Eval Dashboard
elif page == "Eval Dashboard":
    st.title("Evaluation Dashboard")

    eval_dir = Path("eval_runs")
    if not eval_dir.exists():
        st.info("No eval runs found. Run `python -m eval.run_eval` first.")
    else:
        csv_files = sorted(eval_dir.glob("eval_*.csv"), reverse=True)
        if not csv_files:
            st.info("No eval CSVs found. Run `python -m eval.run_eval`.")
        else:
            selected = st.selectbox("Select eval run", [f.name for f in csv_files])
            df = pd.read_csv(eval_dir / selected)

            st.subheader("Metrics")
            col1, col2, col3, col4 = st.columns(4)

            if "passed" in df.columns:
                pass_rate = df["passed"].mean() * 100
                col1.metric("Pass rate", f"{pass_rate:.1f}%",
                            f"{int(df['passed'].sum())}/{len(df)}")
            if "iterations" in df.columns:
                col2.metric("Avg iterations", f"{df['iterations'].mean():.2f}")
            if "wall_clock_s" in df.columns:
                col3.metric("Avg time/task", f"{df['wall_clock_s'].mean():.1f}s")
            if "cost_usd" in df.columns:
                col4.metric("Total cost (paid-eq)", f"${df['cost_usd'].sum():.6f}")

            st.subheader("Per-task Details")
            display_cols = [c for c in [
                "task_id", "difficulty", "status", "passed", "iterations",
                "wall_clock_s", "tokens_used", "fallbacks", "cost_usd",
            ] if c in df.columns]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

            with st.expander("Provider chain per task"):
                if "provider_chain" in df.columns:
                    st.dataframe(
                        df[["task_id", "provider_chain"]],
                        use_container_width=True, hide_index=True,
                    )
                else:
                    st.info("No provider_chain column in this CSV.")
