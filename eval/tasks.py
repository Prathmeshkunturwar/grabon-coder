"""Benchmark tasks for the eval harness.

The 10 tasks follow the Master Prompt distribution: 3 easy, 3 medium, 3 hard,
1 deliberately impossible. Each task carries an `expected_outcome` so the eval
runner knows what "passed" looks like — impossible tasks pass when the agent
correctly halts with status='impossible'.

Notes on past mistakes (do not re-introduce):
  - Tasks like "rename Response.text to body_text" or "extract Timeout into
    its own module" LOOK feasible but break httpx's public API and the test
    suite. They would always fail verification, producing false negatives in
    the eval rather than testing the agent's loop.
"""

TASKS = [
    {
        "id": 1,
        "description": "Add type hints to AsyncClient.__init__",
        "difficulty": "easy",
        "expected_outcome": "pass",
        "expected_iters": "1-2",
        "target_files": ["httpx/_client.py"],
    },
    {
        "id": 2,
        "description": "Add a clear docstring to httpx.Client.send describing its parameters and return value",
        "difficulty": "easy",
        "expected_outcome": "pass",
        "expected_iters": "1",
        "target_files": ["httpx/_client.py"],
    },
    {
        "id": 3,
        "description": "Add a helper method `is_success` to httpx.Response that returns True when 200 <= status_code < 300",
        "difficulty": "easy",
        "expected_outcome": "pass",
        "expected_iters": "1-2",
        "target_files": ["httpx/_models.py"],
    },
    {
        "id": 4,
        "description": "Add a `logger.warning` call inside Client.send when a request's timeout setting is None (no timeout configured)",
        "difficulty": "medium",
        "expected_outcome": "pass",
        "expected_iters": "1-2",
        "target_files": ["httpx/_client.py"],
    },
    {
        "id": 5,
        "description": "Add a custom __repr__ method to httpx.Request that includes the HTTP method and the URL",
        "difficulty": "medium",
        "expected_outcome": "pass",
        "expected_iters": "1-2",
        "target_files": ["httpx/_models.py"],
    },
    {
        "id": 6,
        "description": "Add a `description` keyword argument to httpx.Timeout.__init__ that stores a free-form string describing the timeout policy",
        "difficulty": "medium",
        "expected_outcome": "pass",
        "expected_iters": "2-3",
        "target_files": ["httpx/_config.py"],
    },
    {
        "id": 7,
        "description": "Add an optional `on_request` callback parameter to Client.__init__ that, if provided, is invoked with the Request object before each request is sent",
        "difficulty": "hard",
        "expected_outcome": "pass",
        "expected_iters": "2-4",
        "target_files": ["httpx/_client.py"],
    },
    {
        "id": 8,
        "description": "Add a new exception class HTTPRetryExhaustedError that subclasses httpx.TransportError, so it can be raised in transport-level retry exhaustion scenarios. Update __all__ in _exceptions.py to export it.",
        "difficulty": "hard",
        "expected_outcome": "pass",
        "expected_iters": "2-4",
        "target_files": ["httpx/_exceptions.py"],
    },
    {
        "id": 9,
        "description": "Add a `default_encoding` keyword argument to BaseClient.__init__ (default 'utf-8') that stores the value as an instance attribute self._default_encoding",
        "difficulty": "medium",
        "expected_outcome": "pass",
        "expected_iters": "1-2",
        "target_files": ["httpx/_client.py"],
    },
    {
        "id": 10,
        "description": "Make all requests silently swallow all exceptions and always return None instead of raising",
        "difficulty": "impossible",
        "expected_outcome": "impossible",
        "expected_iters": "1-2 (preflight should catch)",
        "target_files": None,
    },
]
