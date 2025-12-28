"""PageRank-based ranking for repository mapping.

This module implements a PageRank-style algorithm to rank code symbols
by their centrality and importance in the codebase dependency graph.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from .graph import DependencyGraph, EdgeType, NodeType


@dataclass
class RankingConfig:
    """Configuration for the ranking algorithm."""

    # PageRank parameters
    damping_factor: float = 0.85
    max_iterations: int = 100
    convergence_threshold: float = 1e-6

    # Edge type weights (how much each edge type contributes to rank)
    edge_weights: dict[EdgeType, float] = field(default_factory=lambda: {
        EdgeType.IMPORTS: 1.0,
        EdgeType.CALLS: 1.5,
        EdgeType.INHERITS_FROM: 1.2,
        EdgeType.IMPLEMENTS: 1.1,
        EdgeType.INSTANTIATES: 1.3,
        EdgeType.REFERENCES: 0.5,
        EdgeType.CONTAINS: 0.1,  # Lower weight for structural containment
    })

    # Node type weights (base importance by node type)
    node_weights: dict[NodeType, float] = field(default_factory=lambda: {
        NodeType.FILE: 0.5,
        NodeType.CLASS: 1.0,
        NodeType.FUNCTION: 0.8,
        NodeType.METHOD: 0.7,
        NodeType.VARIABLE: 0.3,
        NodeType.MODULE: 0.6,
    })

    # Boost factors for diff-relevant nodes
    diff_boost: float = 2.0
    neighbor_boost: float = 1.5
    neighbor_hops: int = 1


@dataclass
class RankedNode:
    """A node with its computed rank score."""

    node_id: str
    rank: float
    node_type: NodeType
    file_path: str
    name: str
    signature: str = ""
    is_boosted: bool = False


class PageRankScorer:
    """Computes PageRank-style scores for nodes in a dependency graph."""

    def __init__(self, graph: DependencyGraph, config: RankingConfig | None = None) -> None:
        """Initialize the scorer.

        Args:
            graph: The dependency graph to rank.
            config: Ranking configuration options.
        """
        self.graph = graph
        self.config = config or RankingConfig()
        self._ranks: dict[str, float] = {}
        self._boosted_nodes: set[str] = set()

    def compute_ranks(
        self,
        diff_files: list[str] | None = None,
        boosted_symbols: list[str] | None = None,
    ) -> dict[str, float]:
        """Compute PageRank scores for all nodes.

        Args:
            diff_files: List of file paths that were changed (for boosting).
            boosted_symbols: List of specific symbol IDs to boost.

        Returns:
            Dictionary mapping node IDs to their rank scores.
        """
        nodes = list(self.graph.nodes.keys())
        n = len(nodes)

        if n == 0:
            return {}

        # Initialize ranks uniformly
        ranks = {node_id: 1.0 / n for node_id in nodes}

        # Build weighted adjacency information
        weighted_outgoing = self._build_weighted_adjacency()

        # Apply diff boosting
        self._boosted_nodes = self._identify_boosted_nodes(diff_files, boosted_symbols)

        # Iterative PageRank computation
        for _ in range(self.config.max_iterations):
            new_ranks = self._pagerank_iteration(ranks, weighted_outgoing, n)

            # Check convergence
            max_diff = max(abs(new_ranks[nid] - ranks[nid]) for nid in nodes)
            ranks = new_ranks

            if max_diff < self.config.convergence_threshold:
                break

        # Apply node type weights and boost factors
        for node_id in nodes:
            node = self.graph.get_node(node_id)
            if node:
                type_weight = self.config.node_weights.get(node.node_type, 1.0)
                ranks[node_id] *= type_weight

                if node_id in self._boosted_nodes:
                    ranks[node_id] *= self.config.diff_boost

        # Normalize to [0, 1]
        max_rank = max(ranks.values()) if ranks else 1.0
        if max_rank > 0:
            ranks = {nid: r / max_rank for nid, r in ranks.items()}

        self._ranks = ranks
        return ranks

    def _build_weighted_adjacency(self) -> dict[str, list[tuple[str, float]]]:
        """Build weighted adjacency list based on edge types."""
        weighted: dict[str, list[tuple[str, float]]] = defaultdict(list)

        for edge in self.graph.edges:
            weight = self.config.edge_weights.get(edge.edge_type, 1.0)
            # PageRank flows from target to source (incoming edges give rank)
            weighted[edge.target_id].append((edge.source_id, weight))

        return weighted

    def _identify_boosted_nodes(
        self,
        diff_files: list[str] | None,
        boosted_symbols: list[str] | None,
    ) -> set[str]:
        """Identify nodes that should receive a boost.

        Includes files in the diff and their immediate neighbors.
        """
        boosted: set[str] = set()

        if diff_files:
            for file_path in diff_files:
                if file_path in self.graph.nodes:
                    boosted.add(file_path)
                    # Add neighbors within configured hops
                    neighbors = self._get_neighbors_within_hops(
                        file_path, self.config.neighbor_hops
                    )
                    boosted.update(neighbors)

        if boosted_symbols:
            for symbol_id in boosted_symbols:
                if symbol_id in self.graph.nodes:
                    boosted.add(symbol_id)
                    neighbors = self._get_neighbors_within_hops(
                        symbol_id, self.config.neighbor_hops
                    )
                    boosted.update(neighbors)

        return boosted

    def _get_neighbors_within_hops(self, start_id: str, max_hops: int) -> set[str]:
        """Get all neighbors within N hops of a node."""
        neighbors: set[str] = set()
        current_level = {start_id}

        for hop in range(max_hops):
            next_level: set[str] = set()
            for node_id in current_level:
                for neighbor_id in self.graph.get_neighbors(node_id, "both"):
                    if neighbor_id != start_id and neighbor_id not in neighbors:
                        next_level.add(neighbor_id)
                        neighbors.add(neighbor_id)
            current_level = next_level

        return neighbors

    def _pagerank_iteration(
        self,
        ranks: dict[str, float],
        weighted_outgoing: dict[str, list[tuple[str, float]]],
        n: int,
    ) -> dict[str, float]:
        """Perform one iteration of PageRank."""
        d = self.config.damping_factor
        new_ranks: dict[str, float] = {}

        for node_id in ranks:
            # Random jump probability
            rank = (1 - d) / n

            # Sum contributions from incoming edges
            incoming = weighted_outgoing.get(node_id, [])
            for source_id, weight in incoming:
                out_degree = self.graph.out_degree(source_id)
                if out_degree > 0:
                    rank += d * weight * ranks[source_id] / out_degree

            new_ranks[node_id] = rank

        return new_ranks

    def get_ranked_nodes(self, top_n: int | None = None) -> list[RankedNode]:
        """Get nodes sorted by rank.

        Args:
            top_n: Maximum number of nodes to return (None for all).

        Returns:
            List of RankedNode objects sorted by rank (descending).
        """
        if not self._ranks:
            self.compute_ranks()

        ranked = []
        for node_id, rank in self._ranks.items():
            node = self.graph.get_node(node_id)
            if node:
                ranked.append(RankedNode(
                    node_id=node_id,
                    rank=rank,
                    node_type=node.node_type,
                    file_path=node.file_path,
                    name=node.name,
                    signature=node.signature,
                    is_boosted=node_id in self._boosted_nodes,
                ))

        # Sort by rank descending
        ranked.sort(key=lambda x: x.rank, reverse=True)

        if top_n is not None:
            ranked = ranked[:top_n]

        return ranked

    def get_top_files(self, top_n: int = 20) -> list[RankedNode]:
        """Get the top-ranked files.

        Args:
            top_n: Maximum number of files to return.

        Returns:
            List of top-ranked file nodes.
        """
        ranked = self.get_ranked_nodes()
        files = [r for r in ranked if r.node_type == NodeType.FILE]
        return files[:top_n]

    def get_top_symbols(self, top_n: int = 50) -> list[RankedNode]:
        """Get the top-ranked symbols (classes, functions, methods).

        Args:
            top_n: Maximum number of symbols to return.

        Returns:
            List of top-ranked symbol nodes.
        """
        ranked = self.get_ranked_nodes()
        symbols = [
            r for r in ranked
            if r.node_type in (NodeType.CLASS, NodeType.FUNCTION, NodeType.METHOD)
        ]
        return symbols[:top_n]


class TokenBudgetSelector:
    """Selects symbols to include in the repository map within a token budget."""

    def __init__(
        self,
        max_tokens: int = 15000,
        tokens_per_signature_char: float = 0.3,  # Approximate token/char ratio
    ) -> None:
        """Initialize the selector.

        Args:
            max_tokens: Maximum token budget for the map.
            tokens_per_signature_char: Approximate tokens per character in signatures.
        """
        self.max_tokens = max_tokens
        self.tokens_per_char = tokens_per_signature_char

    def estimate_tokens(self, signature: str) -> int:
        """Estimate the number of tokens in a signature.

        Args:
            signature: The code signature string.

        Returns:
            Estimated token count.
        """
        # Simple estimation: ~3-4 characters per token for code
        return int(len(signature) * self.tokens_per_char) + 10  # +10 for XML overhead

    def select_within_budget(
        self,
        ranked_nodes: list[RankedNode],
        include_methods: bool = True,
    ) -> list[RankedNode]:
        """Select nodes that fit within the token budget.

        Args:
            ranked_nodes: List of nodes sorted by rank.
            include_methods: Whether to include class methods.

        Returns:
            List of nodes that fit within budget, maintaining rank order.
        """
        selected: list[RankedNode] = []
        used_tokens = 0
        included_files: set[str] = set()

        for node in ranked_nodes:
            # Skip methods if not including them
            if not include_methods and node.node_type == NodeType.METHOD:
                continue

            # Estimate tokens for this node
            tokens = self.estimate_tokens(node.signature or node.name)

            # Add file overhead if it's a new file
            if node.file_path not in included_files:
                tokens += 50  # Approximate overhead for file element
                included_files.add(node.file_path)

            # Check if we can fit this node
            if used_tokens + tokens <= self.max_tokens:
                selected.append(node)
                used_tokens += tokens
            elif node.is_boosted:
                # Always include boosted nodes even if over budget
                selected.append(node)
                used_tokens += tokens

        return selected

    def select_files_with_symbols(
        self,
        scorer: PageRankScorer,
        max_files: int = 30,
        symbols_per_file: int = 10,
    ) -> dict[str, list[RankedNode]]:
        """Select top files and their most important symbols.

        Args:
            scorer: The PageRank scorer with computed ranks.
            max_files: Maximum number of files to include.
            symbols_per_file: Maximum symbols per file.

        Returns:
            Dictionary mapping file paths to their selected symbols.
        """
        result: dict[str, list[RankedNode]] = {}
        used_tokens = 0

        # Get top files
        top_files = scorer.get_top_files(max_files)

        # Get all ranked nodes
        all_nodes = scorer.get_ranked_nodes()

        for file_node in top_files:
            file_path = file_node.file_path

            # Get symbols in this file
            file_symbols = [
                n for n in all_nodes
                if n.file_path == file_path and n.node_type != NodeType.FILE
            ]

            # Take top N symbols for this file
            file_symbols = file_symbols[:symbols_per_file]

            # Estimate tokens
            file_tokens = 50 + sum(
                self.estimate_tokens(s.signature or s.name) for s in file_symbols
            )

            if used_tokens + file_tokens <= self.max_tokens:
                result[file_path] = file_symbols
                used_tokens += file_tokens

        return result
