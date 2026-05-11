# DEMO Script for GrabOn AI Labs Challenge (Word-for-Word)

**Preparation:**
1. Have the `grabon-coder` directory open in VSCode.
2. Ensure you have activated your `.venv` and loaded `.env`.
3. Open a terminal side-by-side with your browser.

---

### Scene 1: Setup (1 min)
**Action:** Open the terminal and run `./setup.sh` (or `.\setup.ps1` on Windows).
**Script:**
"Hi, I'm Prathmesh. Welcome to my submission for the GrabOn AI Labs Challenge. Let's start from scratch. I'm running the setup script right now. As you can see, it clones the target repository, `httpx`, creates a virtual environment, and installs our dependencies. It's fully reproducible. The vector database is already built and stored locally."

### Scene 2: Happy Path Easy Task (2 min)
**Action:** Run `streamlit run app.py`. Open the UI in your browser. Paste "Add type hints to Client.__init__" in the Submit Task area.
**Script:**
"Here is our Streamlit frontend. Let's submit a simple task: 'Add type hints to Client.__init__'. I'll hit 'Run Agent'. Behind the scenes, LangGraph is kicking off. It retrieves code chunks using our local ChromaDB index, passes them to Gemini Flash to generate a unified diff, and then runs our Verifier Registry, which includes Ruff, MyPy, Pytest, and an LLM-as-reviewer. There we go—it finished! Let's check the Result tab. We see the diff, and the badges below show it passed all tests on iteration 1."

### Scene 3: Multi-File Retrieval Test (3 min)
**Action:** Go back to Submit Task. Paste "Refactor URL parsing in httpx.URL".
**Script:**
"Now let's push the retriever a bit harder. I'm submitting a request to 'Refactor URL parsing in httpx.URL'. This requires the agent to understand not just `_urls.py`, but also how the client uses it. Our retriever first performs a vector search with MiniLM, and then we use a cheap, fast model—Groq's Llama 3.1 8B—to semantically rerank the top results before passing them to the generator. Let's wait a moment... and we've got a generated diff. The verifiers are ensuring the refactor didn't break our tests."

### Scene 4: Impossible-Task Detection (3 min)
**Action:** Go back to Submit Task. Paste "Make all requests silently swallow all exceptions and return None".
**Script:**
"This is my favorite part. I'm asking the agent to 'Make all requests silently swallow all exceptions and return None'. Watch what happens. The agent tries to make the change, but when the Verifier runs Pytest, it immediately fails because httpx has robust tests specifically asserting that exceptions are raised! The LangGraph state machine routes the failure to our 'Analyze Failure' node, powered by Groq. Groq parses the pytest failure, realizes this task directly contradicts the cited test cases, and halts the agent with a status of 'impossible'. It doesn't waste iterations or budget trying to fix something fundamentally broken."

### Scene 5: Eval Dashboard (2 min)
**Action:** Click on the "Eval Dashboard" tab in Streamlit.
**Script:**
"Let's click over to the Eval Dashboard. I've built a harness to run all 10 benchmark tasks automatically. Here you can see the latest run results loaded straight from a CSV. It shows our pass rate, average iterations, and importantly, the total cost. Everything is fully transparent."

### Scene 6: LLM Log Audit (2 min)
**Action:** Open VSCode, open the `state_snapshots` folder, and open the latest `iter_N.json`. Scroll to the `llm_log` array.
**Script:**
"Transparency is key. Here is a state snapshot from one of our runs. If we look at the `llm_log` array, you can audit exactly which provider was used for what role. You'll notice Gemini was only used for generation, while our parsing, ranking, and failure analysis used Groq or Cerebras. We completely respect the documented anti-pattern of using expensive models for cheap tasks."

### Scene 7: Architecture Walkthrough (3 min)
**Action:** Open `agent/graph.py` then `verification/registry.py`.
**Script:**
"Finally, let's briefly look at the architecture. In `agent/graph.py`, you can clearly see the explicit LangGraph edge logic matching the specifications. And in `verification/registry.py`, we implemented a discoverable verifier registry using decorators. If you want to add a new security scanner tomorrow, you just drop a file in the directory with the `@verifier` decorator, and the agent instantly picks it up without touching core code. Thank you for watching!"
