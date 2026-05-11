"""LangGraph state machine for the coding agent.

Graph: retrieve → generate → verify ──► done
                                │
                          analyze_failure ──► retrieve (retry)
                                └──► done (impossible / iter_exhausted)

The graph is compiled once and reused. `run_task()` is the public entry point.
"""
import time
import uuid

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import retrieve, generate, verify, analyze_failure, done
from agent.snapshots import write_snapshot
from models import get_ledger


def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("verify", verify)
    builder.add_node("analyze_failure", analyze_failure)
    builder.add_node("done", done)

    builder.set_entry_point("retrieve")

    # retrieve can short-circuit to done (preflight impossibility) or proceed
    def route_retrieve(state: AgentState) -> str:
        return state.get("next_node", "generate")

    builder.add_conditional_edges(
        "retrieve",
        route_retrieve,
        {"generate": "generate", "done": "done"},
    )

    # generate can short-circuit to done (if preflight marked impossible) or verify
    def route_generate(state: AgentState) -> str:
        return state.get("next_node", "verify")

    builder.add_conditional_edges(
        "generate",
        route_generate,
        {"verify": "verify", "done": "done"},
    )

    def route_verify(state: AgentState) -> str:
        return state.get("next_node", "done")

    builder.add_conditional_edges(
        "verify",
        route_verify,
        {"done": "done", "analyze_failure": "analyze_failure"},
    )

    def route_analyze(state: AgentState) -> str:
        return state.get("next_node", "done")

    builder.add_conditional_edges(
        "analyze_failure",
        route_analyze,
        {"retrieve": "retrieve", "done": "done"},
    )

    builder.add_edge("done", END)

    return builder.compile()


def run_task(
    task: str,
    target_files: list[str] | None = None,
    max_iterations: int = 3,
    max_wall_clock_s: float = 300.0,
    max_tokens_total: int = 100_000,
    on_node: callable = None,
) -> dict:
    """Run the agent on a single task and return the final state dict.

    Budget enforcement (rubric Failure Recovery 20%):
      - max_iterations: hard cap on retrieve/generate/verify cycles.
      - max_wall_clock_s: hard wall-clock cap (default 5 min). Breach -> halt.
      - max_tokens_total: hard ledger-tokens cap. Breach -> halt.
      Breaches set status='budget_exceeded' and record what completed.

    on_node: optional callback(node_name, current_state) for live UI streaming.
    """
    run_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    initial_state: AgentState = {
        "run_id": run_id,
        "task": task,
        "target_files": target_files,
        "status": "init",
        "iteration": 1,
        "max_iterations": max_iterations,
        "chunks": [],
        "diff": "",
        "verification_results": [],
        "failure_context": "",
        "state_version": 0,
        "iteration_history": [],
        "next_node": "",
    }

    graph = build_graph()
    current_state = dict(initial_state)

    for s in graph.stream(initial_state, stream_mode="updates"):
        node_name = list(s.keys())[0]
        updates = s[node_name]

        if updates:
            current_state.update(updates)
        current_state["state_version"] += 1

        snap_id = write_snapshot(current_state, run_id, current_state["state_version"])
        current_state["iteration_history"].append(snap_id)

        if on_node is not None:
            try:
                on_node(node_name, current_state)
            except Exception:
                pass  # UI callback failures must never crash the agent

        # ---- Budget enforcement (checked AFTER each node so we record what ran) ----
        elapsed = time.perf_counter() - t0
        tokens_used = sum(e.tokens_in + e.tokens_out for e in get_ledger())

        if elapsed > max_wall_clock_s:
            current_state["status"] = "budget_exceeded"
            current_state["failure_context"] = (
                f"Wall-clock budget exceeded: {elapsed:.1f}s > {max_wall_clock_s}s "
                f"(last node: {node_name})"
            )
            break
        if tokens_used > max_tokens_total:
            current_state["status"] = "budget_exceeded"
            current_state["failure_context"] = (
                f"Token budget exceeded: {tokens_used} > {max_tokens_total} "
                f"(last node: {node_name})"
            )
            break

    current_state["wall_clock_s"] = time.perf_counter() - t0
    current_state["tokens_used"] = sum(e.tokens_in + e.tokens_out for e in get_ledger())
    return current_state
