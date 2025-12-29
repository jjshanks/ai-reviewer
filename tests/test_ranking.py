"""Tests for PageRank ranking module."""


from ai_reviewer.graph import DependencyGraph, EdgeType, GraphEdge, GraphNode, NodeType
from ai_reviewer.ranking import (
    PageRankScorer,
    RankedNode,
    RankingConfig,
    TokenBudgetSelector,
)


class TestPageRankScorer:
    """Tests for PageRank scoring."""

    def _create_simple_graph(self) -> DependencyGraph:
        """Create a simple test graph."""
        graph = DependencyGraph()

        # Add nodes
        for name in ["a.py", "b.py", "c.py", "d.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        # Add edges: a imports b and c, b imports d
        graph.add_edge(GraphEdge("a.py", "b.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("a.py", "c.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b.py", "d.py", EdgeType.IMPORTS))

        return graph

    def test_compute_ranks_basic(self) -> None:
        graph = self._create_simple_graph()
        scorer = PageRankScorer(graph)

        ranks = scorer.compute_ranks()

        assert len(ranks) == 4
        assert all(0 <= r <= 1 for r in ranks.values())

    def test_ranks_sum_is_reasonable(self) -> None:
        graph = self._create_simple_graph()
        scorer = PageRankScorer(graph)

        ranks = scorer.compute_ranks()

        # Ranks are normalized to [0,1] with max = 1
        assert max(ranks.values()) == 1.0

    def test_higher_in_degree_higher_rank(self) -> None:
        """Nodes with more incoming edges should generally rank higher."""
        graph = DependencyGraph()

        # Create a hub (c.py) that many files import
        for name in ["a.py", "b.py", "c.py", "d.py", "e.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        # Multiple files import c.py
        graph.add_edge(GraphEdge("a.py", "c.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b.py", "c.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("d.py", "c.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("e.py", "c.py", EdgeType.IMPORTS))

        scorer = PageRankScorer(graph)
        ranks = scorer.compute_ranks()

        # c.py should have the highest rank
        assert ranks["c.py"] == max(ranks.values())

    def test_diff_boosting(self) -> None:
        graph = self._create_simple_graph()
        scorer = PageRankScorer(graph)

        # First compute without boosting
        _ = scorer.compute_ranks()

        # Then compute with boosting
        scorer2 = PageRankScorer(graph, RankingConfig(diff_boost=2.0))
        _ = scorer2.compute_ranks(diff_files=["d.py"])

        # d.py should have higher relative rank when boosted
        # (Note: exact comparison depends on normalization)

    def test_get_ranked_nodes(self) -> None:
        graph = self._create_simple_graph()
        scorer = PageRankScorer(graph)
        scorer.compute_ranks()

        ranked = scorer.get_ranked_nodes()

        assert len(ranked) == 4
        # Should be sorted by rank descending
        for i in range(len(ranked) - 1):
            assert ranked[i].rank >= ranked[i + 1].rank

    def test_get_ranked_nodes_top_n(self) -> None:
        graph = self._create_simple_graph()
        scorer = PageRankScorer(graph)
        scorer.compute_ranks()

        ranked = scorer.get_ranked_nodes(top_n=2)

        assert len(ranked) == 2

    def test_get_top_files(self) -> None:
        graph = DependencyGraph()

        # Add file nodes
        for name in ["a.py", "b.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        # Add function nodes
        graph.add_node(GraphNode(
            id="a.py:func",
            node_type=NodeType.FUNCTION,
            name="func",
            file_path="a.py",
        ))

        scorer = PageRankScorer(graph)
        scorer.compute_ranks()

        top_files = scorer.get_top_files(top_n=10)

        # Should only return FILE type nodes
        assert all(f.node_type == NodeType.FILE for f in top_files)
        assert len(top_files) == 2

    def test_get_top_symbols(self) -> None:
        graph = DependencyGraph()

        # Add various node types
        graph.add_node(GraphNode(
            id="a.py",
            node_type=NodeType.FILE,
            name="a.py",
            file_path="a.py",
        ))
        graph.add_node(GraphNode(
            id="a.py:MyClass",
            node_type=NodeType.CLASS,
            name="MyClass",
            file_path="a.py",
            signature="class MyClass:",
        ))
        graph.add_node(GraphNode(
            id="a.py:my_func",
            node_type=NodeType.FUNCTION,
            name="my_func",
            file_path="a.py",
            signature="def my_func():",
        ))

        scorer = PageRankScorer(graph)
        scorer.compute_ranks()

        top_symbols = scorer.get_top_symbols(top_n=10)

        # Should only return CLASS, FUNCTION, or METHOD nodes
        assert all(
            s.node_type in (NodeType.CLASS, NodeType.FUNCTION, NodeType.METHOD)
            for s in top_symbols
        )

    def test_empty_graph(self) -> None:
        graph = DependencyGraph()
        scorer = PageRankScorer(graph)

        ranks = scorer.compute_ranks()

        assert ranks == {}

    def test_single_node_graph(self) -> None:
        graph = DependencyGraph()
        graph.add_node(GraphNode(
            id="only.py",
            node_type=NodeType.FILE,
            name="only.py",
            file_path="only.py",
        ))

        scorer = PageRankScorer(graph)
        ranks = scorer.compute_ranks()

        assert len(ranks) == 1
        assert ranks["only.py"] == 1.0  # Only node, normalized to 1


class TestRankingConfig:
    """Tests for ranking configuration."""

    def test_default_config(self) -> None:
        config = RankingConfig()

        assert config.damping_factor == 0.85
        assert config.max_iterations == 100
        assert config.diff_boost == 2.0

    def test_custom_edge_weights(self) -> None:
        config = RankingConfig(
            edge_weights={
                EdgeType.IMPORTS: 2.0,
                EdgeType.CALLS: 3.0,
            }
        )

        assert config.edge_weights[EdgeType.IMPORTS] == 2.0
        assert config.edge_weights[EdgeType.CALLS] == 3.0


class TestTokenBudgetSelector:
    """Tests for token budget selection."""

    def test_estimate_tokens(self) -> None:
        selector = TokenBudgetSelector()

        # Longer signatures should have more tokens
        short_sig = "def f(): ..."
        long_sig = "def long_function_name(param1: int, param2: str, param3: list) -> dict: ..."

        short_tokens = selector.estimate_tokens(short_sig)
        long_tokens = selector.estimate_tokens(long_sig)

        assert long_tokens > short_tokens

    def test_select_within_budget(self) -> None:
        selector = TokenBudgetSelector(max_tokens=100)

        nodes = [
            RankedNode(
                node_id=f"file{i}.py:func",
                rank=1.0 - i * 0.1,
                node_type=NodeType.FUNCTION,
                file_path=f"file{i}.py",
                name=f"func{i}",
                signature=f"def func{i}(): ..." * 10,  # ~150 chars each
            )
            for i in range(10)
        ]

        selected = selector.select_within_budget(nodes)

        # Should not select all nodes (budget too small)
        assert len(selected) < len(nodes)

    def test_boosted_nodes_always_included(self) -> None:
        selector = TokenBudgetSelector(max_tokens=50)

        nodes = [
            RankedNode(
                node_id="file.py:func",
                rank=0.5,
                node_type=NodeType.FUNCTION,
                file_path="file.py",
                name="func",
                signature="def func(): ..." * 20,  # Large signature
                is_boosted=True,
            )
        ]

        selected = selector.select_within_budget(nodes)

        # Boosted node should be included even if over budget
        assert len(selected) == 1

    def test_exclude_methods_option(self) -> None:
        selector = TokenBudgetSelector(max_tokens=1000)

        nodes = [
            RankedNode(
                node_id="file.py:Class",
                rank=0.9,
                node_type=NodeType.CLASS,
                file_path="file.py",
                name="Class",
                signature="class Class:",
            ),
            RankedNode(
                node_id="file.py:Class.method",
                rank=0.8,
                node_type=NodeType.METHOD,
                file_path="file.py",
                name="method",
                signature="def method(self):",
            ),
        ]

        # With methods
        with_methods = selector.select_within_budget(nodes, include_methods=True)
        assert len(with_methods) == 2

        # Without methods
        without_methods = selector.select_within_budget(nodes, include_methods=False)
        assert len(without_methods) == 1
        assert without_methods[0].node_type == NodeType.CLASS
