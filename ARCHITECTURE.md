# Architecture Decisions

Real design decisions made while rebuilding an existing project in LangGraph and LangChain.

---

## 1. This is a deliberate rebuild, not a new project

**Decision:** re-implement the existing multi-agent trip planner's exact architecture (Planner, budget short-circuit, parallel research, Synthesizer) in LangGraph, rather than build something new.

**Why:** the original system's logic and behavior were already validated. Rebuilding it with a different orchestration approach isolates a genuine, answerable question — what does the framework actually change — rather than conflating a new tool with a new task.

---

## 2. LangChain used selectively, not uniformly

**Decision:** the weather/geocoding node uses LangChain's `@tool` and `bind_tools` abstractions. The flights and hotels nodes, which require Anthropic's server-side web search tool, use the raw Anthropic SDK instead.

**Why — a real, evidence-based finding, not a default choice:** LangChain's tool decorator genuinely simplified the client-side weather/geocoding tools, auto-generating the JSON schema from function signatures. But when the same approach was tried for web-search-enabled nodes, `response.content` came back as a list mixing clean text with raw `server_tool_use` and `web_search_tool_result` metadata (including large encrypted content blobs) — requiring manual filtering logic that the raw SDK's `response.content` (already validated in the original project) did not need. After hitting this messiness twice (Flights, then Hotels) and introducing a real copy-paste bug while patching around it, the decision was made to revert both to the raw SDK rather than keep working around an immature integration path.

---

## 3. All three research nodes gated behind a single conditional return — a real bug caught and fixed

**Problem found:** an early version of the graph used `add_conditional_edges` for the Flights path only, with Hotels and Weather connected via separate, unconditional `add_edge` calls from the same source node. This meant an infeasible trip would still trigger real, wasted API calls for hotel and weather research, even though the pipeline was supposed to short-circuit entirely.

**Fix:** `route_after_budget` now returns a *list* of node names — either `["reject_trip"]` alone, or all three research node names together — and a single `add_conditional_edges` call handles all three. This correctly gates every research node behind the same real decision, matching the original project's actual short-circuit behavior.

**Why this is worth documenting:** it's a genuine example of how easy it is to accidentally leave part of a system outside a conditional gate when adding nodes incrementally — and how LangGraph's list-based conditional routing (rather than juggling a mix of conditional and unconditional edges) is the correct way to express "these steps all depend on the same decision."

---

## 4. Added a review/retry loop — the one capability the original design didn't have

**Decision:** add a `review` node after `synthesize` that evaluates the final plan against real criteria (does it cover flights, hotels, weather, and a clear budget verdict); on failure, it loops back to `plan_trip_request` with specific feedback, capped at 2 retries via a `retry_count` field in state.

**Why:** the original `asyncio`-based project had no equivalent mechanism — adding conditional re-execution of an earlier stage, informed by a later stage's evaluation, would have required meaningfully more manual state-tracking and control flow to implement correctly by hand. This is the clearest, most genuine demonstration of what LangGraph's structure enables that the original architecture did not.

**Real, necessary detail:** the retry only has value because the Planner's prompt was updated to actually incorporate the review feedback into its second attempt — looping back to a node whose behavior doesn't change based on the failure reason would just regenerate the same output and fail again.

---

## Honest, known limitations

- The review/retry loop was built and verified to run correctly, but the real test run passed review on the first attempt — the retry path itself has not yet been observed firing on a genuinely failing case.
- LangChain's web-search integration issues are specific to this SDK version and integration path at the time of writing; this may improve in future LangChain releases and should not be read as a permanent verdict on the library.
- This project is a structural comparison, not a rigorous evaluation — there is no scored, multi-example benchmark comparing the LangGraph version's output quality against the original `asyncio` version's, only a confirmation that both produce correct, complete results.
