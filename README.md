# 🔍 AI Deep Research Agent — Multi-Agent Workflow

A venture capital analyst spends hours researching startups, markets and competitors.
This agent automates that process : given a research question, it autonomously
searches the web, summarizes sources, cross-references information and produces
a structured investment-ready report — in minutes instead of hours.

---

## Why multi-agent ?

A single LLM call can't do good research. Good research requires :

```
  Single LLM call :               Multi-agent pipeline :
  ┌──────────────────┐            ┌─────────────────────────────┐
  │ "Research Fintech │            │  Agent 1 : Plan             │
  │  in Morocco"      │            │  → decompose into sub-tasks │
  │                   │            ├─────────────────────────────┤
  │ → generic answer  │            │  Agent 2 : Search           │
  │   from training   │            │  → query web, find sources  │
  │   data (outdated) │            ├─────────────────────────────┤
  └──────────────────┘            │  Agent 3 : Analyze          │
                                  │  → read & extract insights  │
                                  ├─────────────────────────────┤
                                  │  Agent 4 : Write            │
                                  │  → synthesize final report  │
                                  └─────────────────────────────┘
                                  → current, sourced, structured
```

---

## Agent architecture — LangGraph

```python
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import TavilySearchResults
from typing import TypedDict, List
import operator

# State shared across all agents
class ResearchState(TypedDict):
    query:        str
    sub_queries:  List[str]
    search_results: List[dict]
    analyses:     List[str]
    final_report: str
    sources:      List[str]

# Initialize LLM and search tool
llm    = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.1)
search = TavilySearchResults(max_results=5)

# ─────────────────────────────────────────
# Agent 1 : Planner
# Decomposes the main query into focused sub-queries
# ─────────────────────────────────────────
def planner_agent(state: ResearchState) -> ResearchState:
    prompt = f"""
    You are a research director at a venture capital firm.
    Break down this research question into 4-5 specific, focused sub-queries
    that will provide comprehensive coverage.

    Main question: {state['query']}

    Return only a JSON array of sub-queries:
    ["sub-query 1", "sub-query 2", ...]
    """
    response    = llm.invoke(prompt)
    import json
    sub_queries = json.loads(response.content)
    return {**state, "sub_queries": sub_queries}

# ─────────────────────────────────────────
# Agent 2 : Searcher
# Runs web searches for each sub-query
# ─────────────────────────────────────────
def searcher_agent(state: ResearchState) -> ResearchState:
    all_results = []

    for sub_query in state["sub_queries"]:
        results = search.invoke(sub_query)
        for r in results:
            all_results.append({
                "query":   sub_query,
                "title":   r.get("title", ""),
                "content": r.get("content", "")[:1000],  # truncate
                "url":     r.get("url", "")
            })

    sources = list(set(r["url"] for r in all_results))
    return {**state, "search_results": all_results, "sources": sources}

# ─────────────────────────────────────────
# Agent 3 : Analyzer
# Extracts key insights from search results
# ─────────────────────────────────────────
def analyzer_agent(state: ResearchState) -> ResearchState:
    analyses = []

    # Group results by sub-query
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in state["search_results"]:
        grouped[r["query"]].append(r)

    for sub_query, results in grouped.items():
        context = "\n\n".join(
            f"Source: {r['title']}\n{r['content']}"
            for r in results
        )
        prompt = f"""
        Analyze these sources and extract the key findings relevant to:
        "{sub_query}"

        Focus on: facts, figures, trends, risks and opportunities.

        Sources:
        {context}

        Key findings (bullet points):
        """
        response = llm.invoke(prompt)
        analyses.append(f"### {sub_query}\n{response.content}")

    return {**state, "analyses": analyses}

# ─────────────────────────────────────────
# Agent 4 : Report Writer
# Synthesizes all analyses into a final report
# ─────────────────────────────────────────
def writer_agent(state: ResearchState) -> ResearchState:
    analyses_text = "\n\n".join(state["analyses"])

    prompt = f"""
    You are a senior investment analyst at a pan-Africa VC firm.
    Write a comprehensive research report based on these analyses.

    Original question: {state['query']}

    Analyses:
    {analyses_text}

    Write the report in this format:
    # Research Report: [Topic]

    ## Executive Summary
    (3-4 sentences capturing the most important findings)

    ## Market Overview
    (key market data, size, growth trends)

    ## Key Players & Landscape
    (main actors, competitive dynamics)

    ## Opportunities
    (specific investment or business opportunities identified)

    ## Risks & Challenges
    (key risks to monitor)

    ## Conclusion & Recommendations
    (actionable next steps)

    ## Sources
    (list the sources used)
    """
    response = llm.invoke(prompt)
    report   = response.content + "\n\n## Sources\n" + \
               "\n".join(f"- {s}" for s in state["sources"])

    return {**state, "final_report": report}

# ─────────────────────────────────────────
# Build the graph
# ─────────────────────────────────────────
def build_research_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner",  planner_agent)
    graph.add_node("searcher", searcher_agent)
    graph.add_node("analyzer", analyzer_agent)
    graph.add_node("writer",   writer_agent)

    graph.set_entry_point("planner")
    graph.add_edge("planner",  "searcher")
    graph.add_edge("searcher", "analyzer")
    graph.add_edge("analyzer", "writer")
    graph.add_edge("writer",   END)

    return graph.compile()

# Run the agent
agent = build_research_graph()

result = agent.invoke({
    "query": "Fintech ecosystem in Morocco — key players, growth trends and investment opportunities",
    "sub_queries": [], "search_results": [],
    "analyses": [], "final_report": "", "sources": []
})

print(result["final_report"])
```

---

## Example output structure

```markdown
# Research Report: Fintech in Morocco

## Executive Summary
Morocco's fintech sector has grown 40% YoY since 2021, driven by
Bank Al-Maghrib's regulatory sandbox and 60%+ smartphone penetration...

## Market Overview
- Market size: $2.1B (2024), projected $4.8B by 2028
- Key segments: mobile payments (45%), lending (28%), insurance tech (15%)
- 180+ active fintech startups as of 2024

## Key Players & Landscape
- CIH Bank, Attijariwafa Bank (traditional → digital)
- Chari, Flouci, Payd (neobanks / payments)
- CMI (payment infrastructure)

## Opportunities
- SME lending gap: 65% of SMEs underserved by traditional banks
- Cross-border payments: 8.5B MAD in annual remittances
...
```

---

## What I learned

The quality of the **planner agent** determines the quality of everything else.
A vague sub-query produces vague search results. The trick is to prompt the
planner to generate queries that are specific enough to return factual sources,
but broad enough to capture different angles of the topic.

For VC research specifically, prompting the planner to always include one
sub-query on "risks" and one on "recent funding activity" consistently
produces more complete and useful reports than generic decomposition.

---

*Project built as part of Engineering degree — ENSET Mohammedia*
*By **Abderrahmane Elouafi** · [LinkedIn](https://www.linkedin.com/in/abderrahmane-elouafi-43226736b/) · [Portfolio](https://my-first-porfolio-six.vercel.app/)*
