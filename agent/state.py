from typing import TypedDict, Any

class AgentState(TypedDict):
    run_id: str
    task: str
    target_files: list[str] | None
    
    status: str
    iteration: int
    max_iterations: int
    
    chunks: list[dict[str, Any]]
    diff: str
    verification_results: list[dict[str, Any]]
    failure_context: str
    
    state_version: int
    iteration_history: list[str]
    next_node: str  # For routing
