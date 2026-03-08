import json
import re
from typing import Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph

from app.analytics.agent_trace import add_trace, clear_trace
from app.llm.groq_client import GroqClient
from app.tools.calculator import calculator
from app.tools.search import search_web
from app.tools.web_reader import read_webpage


ToolName = Literal["calculator", "search_web", "read_webpage"]
Action = Literal["tool", "final"]


class AgentState(TypedDict, total=False):
    """State passed between LangGraph nodes."""

    query: str
    next_action: Action
    tool_name: Optional[ToolName]
    tool_input: Optional[str]
    last_tool_name: Optional[ToolName]
    last_tool_input: Optional[str]
    tool_output: Optional[str]
    available_urls: list[str]
    final_answer: Optional[str]
    step_count: int


def _extract_urls_from_search_output(tool_output: Optional[str]) -> list[str]:
    if not tool_output:
        return []

    try:
        parsed = json.loads(tool_output)
    except Exception:
        return []

    if not isinstance(parsed, list):
        return []

    urls: list[str] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if isinstance(url, str) and url and url not in urls:
            urls.append(url)

    return urls


def _build_tool_context(state: AgentState) -> str:
    tool_output = state.get("tool_output")
    if not tool_output:
        return ""

    last_tool_name = state.get("last_tool_name")
    last_tool_input = state.get("last_tool_input") or ""
    context_parts = [
        "\n\nPrevious tool call:",
        f"- tool_name: {last_tool_name}",
        f"- tool_input: {last_tool_input}",
        "Previous tool result:",
        f"{tool_output}",
    ]

    available_urls = state.get("available_urls") or []
    if last_tool_name == "search_web" and available_urls:
        formatted_urls = "\n".join(f"- {url}" for url in available_urls)
        context_parts.extend(
            [
                "",
                "URLs extracted from the search results:",
                formatted_urls,
                "",
                "Important workflow rule:",
                "If one of these URLs looks relevant, call read_webpage with the exact URL before doing another search_web call.",
                "Only call search_web again if the results are empty, broken, or clearly off-topic.",
            ]
        )

    return "\n".join(context_parts)


def _basic_format_final_answer(answer: str) -> str:
    cleaned = answer.strip()
    if not cleaned:
        return "Answer\n\nSummary:\n- No final answer available."

    lines = [line.strip(" -•\t") for line in cleaned.splitlines() if line.strip()]
    sentence_source = " ".join(lines) if lines else cleaned
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", sentence_source)
        if part.strip()
    ]

    title = lines[0][:80].rstrip(":.!?") if lines else "Answer"
    summary = sentences[0] if sentences else cleaned[:160]
    key_points = sentences[1:5] if len(sentences) > 1 else []

    formatted_lines = [title, "", summary, "", "Key Points:"]
    if key_points:
        formatted_lines.extend(f"- {point}" for point in key_points)
    else:
        formatted_lines.append(f"- {summary}")

    return "\n".join(formatted_lines)


def _format_final_answer(query: str, answer: str, tool_output: Optional[str] = None) -> str:
    cleaned_answer = answer.strip()
    if not cleaned_answer:
        return _basic_format_final_answer(answer)

    client = GroqClient()
    formatting_prompt = f"""
You are formatting an AI agent's final response for Telegram.

Reformat the answer to be concise, factual, and easy to scan.

Required structure:
Title / Topic

One-sentence summary.

Key Points:
- Point 1
- Point 2
- Point 3

Details:
- Optional supporting point
- Optional supporting point

Rules:
- Preserve the original facts.
- Prefer short bullet points over paragraphs.
- If this is an article summary, extract the main ideas as bullets.
- Keep the total response compact and Telegram-friendly.
- Omit the Details section if it is unnecessary.
- Return plain text only.

User query:
{query}

Tool output context (if any):
{tool_output or 'None'}

Original final answer:
{cleaned_answer}
"""

    try:
        formatted = client.generate_sync(formatting_prompt).strip()
    except Exception:
        formatted = ""

    if not formatted:
        return _basic_format_final_answer(cleaned_answer)

    return formatted


def reasoning_node(state: AgentState) -> AgentState:
    """
    Use the Groq client to decide the next action and, if appropriate,
    produce a final answer.
    """
    client = GroqClient()

    step = state.get("step_count", 0) + 1
    tool_context = _build_tool_context(state)

    instruction = f"""
You are a reasoning agent with access to three tools:
- 'calculator(expression: str)' for arithmetic expressions.
- 'search_web(query: str)' for web search. It returns search results that may include URLs.
- 'read_webpage(url: str)' to fetch and read the main text content of a web page.

Your job is to choose the next step in a deliberate workflow.

Before using any tool for a research or comparison question, first create a short internal research plan.
This plan is for your own reasoning only and must never be shown to the user.
Use the plan to decide which tool to call next.

Internal planning template:
PLAN
1. Search for the topic
2. Identify relevant sources
3. Read 2-3 webpages
4. Compare and synthesize information
5. Produce a structured final answer

Adapt the plan to the user's question when helpful. For example, for a comparison question,
you may plan separate searches for each product or company before reading sources.

Preferred workflow for web-information questions:
1. Call search_web(query)
2. Identify 2-3 relevant URLs from the search results when multiple strong sources are available
3. Call read_webpage(url) for each selected URL across multiple reasoning steps
4. Compare the information from those sources, especially if they differ in emphasis or facts
5. Synthesize a final answer grounded in multiple sources

You work in multiple steps. At each step, choose either to call a tool
or to provide the final answer.

The 'search_web' tool returns a JSON array of objects, each with:
- 'index': string index of the result,
- 'title': the page title,
- 'url': the page URL,
- 'snippet': a short text snippet.

If search results contain useful URLs, you may call 'read_webpage(url)'
to retrieve full article content before answering. You may read multiple
webpages if needed.

If the previous tool was search_web and it returned relevant URLs, your next action should usually be read_webpage, not another search_web call.
When the search results show multiple relevant sources, prefer reading 2-3 different pages before answering instead of relying on a single source.
Do not repeat search_web with a very similar query when you already have promising URLs to inspect.
Once you have read 2-3 relevant webpages and can answer the question well, stop using tools and produce the final answer.
Only continue searching or reading beyond that if the pages are clearly irrelevant, incomplete, or conflicting in a way that requires one more source.

Typical workflow:
- Use 'search_web' to find relevant pages for open-ended or news/information queries.
- Choose 2-3 'url' values from the JSON results when multiple relevant sources are available.
- Call 'read_webpage(url)' on those URLs to fetch and read the page content over multiple steps.
- Compare the sources and note any agreement, disagreement, or missing details.
- Use the fetched content plus the original question to produce the final answer.
- When the tool output already provides enough information to answer confidently, return a final answer instead of calling another tool.

Research quality rules:
- For factual, news, or article-summary questions, prefer multiple sources over a single source when possible.
- If one source is incomplete or ambiguous, read another relevant source before answering.
- If sources conflict, mention the difference clearly in the final answer rather than hiding it.
- Base key points in the final answer on information supported by the pages you read.
- Execute the plan step by step, but keep it internal; the user should only receive the final synthesized answer.
- Avoid infinite loops: after enough evidence from 2-3 good sources, produce the final answer.

Respond ONLY in valid JSON with the keys:
{{"action": "tool" | "final",
    "tool_name": "calculator" | "search_web" | "read_webpage" | null,
  "tool_input": "string or null",
  "answer": "string or null"}}.

JSON rules:
- If action is "tool", set "answer" to null.
- If action is "final", set "tool_name" and "tool_input" to null.
- Use the exact tool names shown above.

Step: {step}
User query: "{state['query']}"{tool_context}
"""

    raw = client.generate_sync(instruction)

    action: Action = "final"
    tool_name: Optional[ToolName] = None
    tool_input: Optional[str] = None
    answer: Optional[str] = None
    decision: Optional[dict] = None

    try:
        parsed = json.loads(raw)
        decision = parsed
        act_value = str(parsed.get("action", "final")).lower()
        if act_value == "tool":
            action = "tool"
        else:
            action = "final"

        tn = parsed.get("tool_name")
        if isinstance(tn, str):
            normalized_tool_name = "search_web" if tn == "search" else tn
            if normalized_tool_name in ("calculator", "search_web", "read_webpage"):
                tool_name = normalized_tool_name  # type: ignore[assignment]

        ti = parsed.get("tool_input")
        if isinstance(ti, str):
            tool_input = ti

        ans = parsed.get("answer")
        if isinstance(ans, str):
            answer = ans
    except Exception:
        # Fallback: if we cannot parse JSON, do NOT expose the raw LLM output
        # (which may contain tool instructions) to the user.
        action = "final"
        answer = "I'm sorry, I couldn't interpret my own reasoning for this query."
        decision = {"action": action, "answer": answer}

    if decision is not None:
        print("Agent decision:", decision)
        add_trace("reason", decision)

    new_state: AgentState = dict(state)
    new_state["step_count"] = step
    new_state["next_action"] = action
    new_state["tool_name"] = tool_name
    new_state["tool_input"] = tool_input

    # Safety guard: if too many steps, stop requesting further tools.
    if step >= 10 and not answer:
        action = "final"
        new_state["next_action"] = action

    if action == "tool" and not tool_name:
        action = "final"
        new_state["next_action"] = action
        answer = "I'm sorry, I couldn't choose a valid tool for this request."

    if action == "final" and not answer:
        answer = "I'm sorry, I couldn't produce a final answer from the available information."

    if action == "final" and answer:
        # Log the final answer chosen by the agent.
        if decision is not None and isinstance(decision, dict) and "answer" in decision:
            final_logged = decision["answer"]
        else:
            final_logged = answer
        print("Final answer:", final_logged)
        add_trace("final_answer", final_logged)
        new_state["final_answer"] = answer or "I'm not sure how to respond."

    return new_state


def tool_node(state: AgentState) -> AgentState:
    """
    Execute the chosen tool (calculator, search_web, or read_webpage)
    and store its output.
    """
    tool_name = state.get("tool_name")
    tool_input = state.get("tool_input") or state["query"]

    print("Executing tool:", tool_name, "Input:", tool_input)
    add_trace("tool_call", {"tool": tool_name, "input": tool_input})

    if tool_name == "calculator":
        result = calculator(tool_input)
    elif tool_name == "search_web":
        result = search_web(tool_input)
    elif tool_name == "read_webpage":
        result = read_webpage(tool_input)
    else:
        result = "No valid tool selected."

    print("Tool result:", result)
    add_trace("tool_result", result)

    new_state: AgentState = dict(state)
    new_state["last_tool_name"] = tool_name
    new_state["last_tool_input"] = tool_input
    new_state["tool_output"] = result
    if tool_name == "search_web":
        new_state["available_urls"] = _extract_urls_from_search_output(result)
    else:
        new_state["available_urls"] = []

    # Clear tool selection; the next reasoning step will decide again.
    new_state["tool_name"] = None
    new_state["tool_input"] = None
    new_state["next_action"] = "final"  # default; reasoning may override

    return new_state


def final_node(state: AgentState) -> AgentState:
    """
    Final answer node; no-op that simply passes through the state.
    """
    return state


def _build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("reason", reasoning_node)
    graph.add_node("tool", tool_node)
    graph.add_node("final", final_node)

    graph.set_entry_point("reason")

    def route_from_reason(state: AgentState) -> str:
        if state.get("next_action") == "tool":
            return "tool"
        return "final"

    graph.add_conditional_edges(
        "reason",
        route_from_reason,
        {
            "tool": "tool",
            "final": "final",
        },
    )

    # After executing a tool, go back to reasoning for another step.
    graph.add_edge("tool", "reason")
    graph.add_edge("final", END)

    return graph


_WORKFLOW = _build_graph().compile()


def run_agent(query: str) -> str:
    """
    Run a multi-step reasoning loop using the LangGraph-style nodes.

    The loop:
    - Calls the reasoning node to decide whether to use a tool or give a final answer
    - Executes tools internally when requested
    - Feeds tool results back into the reasoning step
    - Stops when a final answer is produced or max_steps is reached
    """
    # Start each run with a fresh trace history.
    clear_trace()

    state: AgentState = {
        "query": query,
        "step_count": 0,
    }
    max_steps = 10

    for _ in range(max_steps):
        state = reasoning_node(state)

        if state.get("next_action") == "tool":
            state = tool_node(state)
            continue

        final = state.get("final_answer")
        if final:
            return _format_final_answer(
                state.get("query", ""),
                final,
                state.get("tool_output"),
            )

    # Safety fallback if no final answer after max_steps:
    # force a best-effort answer using the information gathered so far.
    final = state.get("final_answer")
    if final:
        return final

    client = GroqClient()
    summary_prompt = f"""
You are finalizing an answer after several reasoning steps.

Original user query:
{state.get('query', '')}

Tool results so far (if any):
{state.get('tool_output', 'None')}

Using only this information, provide the best possible concise answer to the user's query.
"""
    summary = client.generate_sync(summary_prompt)
    return _format_final_answer(
        state.get("query", ""),
        summary,
        state.get("tool_output"),
    )

