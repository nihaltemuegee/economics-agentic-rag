"""A tiny LangGraph-style state graph engine.

This mirrors the small slice of LangGraph's API this project actually uses
(`StateGraph`, `START`, `END`, `add_node`, `add_edge`, `add_conditional_edges`,
`compile().invoke(...)`) in pure Python, with no dependency on the `langgraph`
package. Each node is a function that takes the current state dict and
returns a dict of updates, which are merged into the state before the next
node runs.
"""

from __future__ import annotations

from typing import Any, Callable

START = "__start__"
END = "__end__"

NodeFn = Callable[[dict[str, Any]], dict[str, Any] | None]
ConditionFn = Callable[[dict[str, Any]], str]


class StateGraph:
    def __init__(self, state_schema: Any = None) -> None:
        self.nodes: dict[str, NodeFn] = {}
        self.edges: dict[str, str] = {}
        self.conditional_edges: dict[str, tuple[ConditionFn, dict[str, str]]] = {}
        self.entry_point: str | None = None

    def add_node(self, name: str, fn: NodeFn) -> None:
        self.nodes[name] = fn

    def add_edge(self, from_node: str, to_node: str) -> None:
        if from_node == START:
            self.entry_point = to_node
        else:
            self.edges[from_node] = to_node

    def add_conditional_edges(
        self, from_node: str, condition: ConditionFn, mapping: dict[str, str]
    ) -> None:
        self.conditional_edges[from_node] = (condition, mapping)

    def compile(self) -> "CompiledGraph":
        if self.entry_point is None:
            raise ValueError("Graph has no entry point. Call add_edge(START, ...) first.")
        return CompiledGraph(self)


class CompiledGraph:
    def __init__(self, graph: StateGraph) -> None:
        self._graph = graph

    def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        state = dict(initial_state)
        current = self._graph.entry_point

        while current is not None and current != END:
            node_fn = self._graph.nodes[current]
            updates = node_fn(state) or {}
            state.update(updates)

            if current in self._graph.conditional_edges:
                condition, mapping = self._graph.conditional_edges[current]
                branch = condition(state)
                current = mapping[branch]
            else:
                current = self._graph.edges.get(current, END)

        return state
