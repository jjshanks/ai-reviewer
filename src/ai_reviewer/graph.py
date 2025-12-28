"""Dependency graph for repository mapping.

This module provides data structures and algorithms for building and analyzing
the dependency relationships between code symbols (imports, calls, inheritance).
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

from .cst_parser import CSTParser, Language
from .symbols import (
    FileSymbols,
    ImportInfo,
    SymbolExtractor,
)


class EdgeType(Enum):
    """Types of edges in the dependency graph."""

    IMPORTS = "imports"
    CALLS = "calls"
    INHERITS_FROM = "inherits_from"
    IMPLEMENTS = "implements"
    INSTANTIATES = "instantiates"
    REFERENCES = "references"
    CONTAINS = "contains"  # File contains symbol, class contains method


class NodeType(Enum):
    """Types of nodes in the dependency graph."""

    FILE = "file"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"
    MODULE = "module"


@dataclass
class GraphNode:
    """A node in the dependency graph."""

    id: str  # Unique identifier (e.g., "path/to/file.py:ClassName.method_name")
    node_type: NodeType
    name: str
    file_path: str
    start_line: int = 0
    end_line: int = 0
    signature: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphNode):
            return False
        return self.id == other.id


@dataclass
class GraphEdge:
    """An edge in the dependency graph."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    metadata: dict[str, str] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.source_id, self.target_id, self.edge_type))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphEdge):
            return False
        return (
            self.source_id == other.source_id
            and self.target_id == other.target_id
            and self.edge_type == other.edge_type
        )


class DependencyGraph:
    """A directed graph representing dependencies between code symbols.

    The graph captures relationships like:
    - File imports another module
    - Function calls another function
    - Class inherits from another class
    - Code instantiates a class
    """

    def __init__(self) -> None:
        """Initialize an empty dependency graph."""
        self._nodes: dict[str, GraphNode] = {}
        self._edges: set[GraphEdge] = set()
        self._outgoing: dict[str, set[str]] = defaultdict(set)
        self._incoming: dict[str, set[str]] = defaultdict(set)
        self._edges_by_type: dict[EdgeType, set[GraphEdge]] = defaultdict(set)

    @property
    def nodes(self) -> dict[str, GraphNode]:
        """Get all nodes in the graph."""
        return self._nodes

    @property
    def edges(self) -> set[GraphEdge]:
        """Get all edges in the graph."""
        return self._edges

    def add_node(self, node: GraphNode) -> None:
        """Add a node to the graph.

        Args:
            node: The node to add.
        """
        self._nodes[node.id] = node

    def add_edge(self, edge: GraphEdge) -> None:
        """Add an edge to the graph.

        Args:
            edge: The edge to add.
        """
        self._edges.add(edge)
        self._outgoing[edge.source_id].add(edge.target_id)
        self._incoming[edge.target_id].add(edge.source_id)
        self._edges_by_type[edge.edge_type].add(edge)

    def get_node(self, node_id: str) -> GraphNode | None:
        """Get a node by its ID.

        Args:
            node_id: The unique node identifier.

        Returns:
            The node if found, None otherwise.
        """
        return self._nodes.get(node_id)

    def get_outgoing_edges(self, node_id: str) -> list[GraphEdge]:
        """Get all edges originating from a node.

        Args:
            node_id: The source node ID.

        Returns:
            List of edges with this node as source.
        """
        target_ids = self._outgoing.get(node_id, set())
        return [e for e in self._edges if e.source_id == node_id and e.target_id in target_ids]

    def get_incoming_edges(self, node_id: str) -> list[GraphEdge]:
        """Get all edges pointing to a node.

        Args:
            node_id: The target node ID.

        Returns:
            List of edges with this node as target.
        """
        source_ids = self._incoming.get(node_id, set())
        return [e for e in self._edges if e.target_id == node_id and e.source_id in source_ids]

    def get_neighbors(self, node_id: str, direction: str = "both") -> set[str]:
        """Get neighboring node IDs.

        Args:
            node_id: The node to get neighbors for.
            direction: "outgoing", "incoming", or "both".

        Returns:
            Set of neighbor node IDs.
        """
        neighbors: set[str] = set()
        if direction in ("outgoing", "both"):
            neighbors.update(self._outgoing.get(node_id, set()))
        if direction in ("incoming", "both"):
            neighbors.update(self._incoming.get(node_id, set()))
        return neighbors

    def get_edges_by_type(self, edge_type: EdgeType) -> set[GraphEdge]:
        """Get all edges of a specific type.

        Args:
            edge_type: The type of edges to retrieve.

        Returns:
            Set of edges with the specified type.
        """
        return self._edges_by_type.get(edge_type, set())

    def in_degree(self, node_id: str) -> int:
        """Get the in-degree (number of incoming edges) for a node.

        Args:
            node_id: The node ID.

        Returns:
            Number of incoming edges.
        """
        return len(self._incoming.get(node_id, set()))

    def out_degree(self, node_id: str) -> int:
        """Get the out-degree (number of outgoing edges) for a node.

        Args:
            node_id: The node ID.

        Returns:
            Number of outgoing edges.
        """
        return len(self._outgoing.get(node_id, set()))

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all its connected edges.

        Args:
            node_id: The node ID to remove.
        """
        if node_id not in self._nodes:
            return

        # Remove all connected edges
        edges_to_remove = [
            e for e in self._edges
            if e.source_id == node_id or e.target_id == node_id
        ]
        for edge in edges_to_remove:
            self._edges.discard(edge)
            self._edges_by_type[edge.edge_type].discard(edge)
            self._outgoing[edge.source_id].discard(edge.target_id)
            self._incoming[edge.target_id].discard(edge.source_id)

        # Remove the node
        del self._nodes[node_id]

    def bfs(self, start_id: str, max_depth: int = -1) -> Iterator[tuple[str, int]]:
        """Breadth-first search from a starting node.

        Args:
            start_id: The starting node ID.
            max_depth: Maximum depth to traverse (-1 for unlimited).

        Yields:
            Tuples of (node_id, depth).
        """
        if start_id not in self._nodes:
            return

        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(start_id, 0)]

        while queue:
            node_id, depth = queue.pop(0)

            if node_id in visited:
                continue
            if max_depth >= 0 and depth > max_depth:
                continue

            visited.add(node_id)
            yield node_id, depth

            for neighbor_id in self._outgoing.get(node_id, set()):
                if neighbor_id not in visited:
                    queue.append((neighbor_id, depth + 1))

    def get_connected_component(self, start_id: str, max_hops: int = 1) -> set[str]:
        """Get all nodes within N hops of a starting node.

        Args:
            start_id: The starting node ID.
            max_hops: Maximum number of hops (edges) to traverse.

        Returns:
            Set of node IDs within the specified distance.
        """
        connected: set[str] = set()
        for node_id, _ in self.bfs(start_id, max_depth=max_hops):
            connected.add(node_id)
        return connected

    def node_count(self) -> int:
        """Get the total number of nodes."""
        return len(self._nodes)

    def edge_count(self) -> int:
        """Get the total number of edges."""
        return len(self._edges)


class GraphBuilder:
    """Builds a dependency graph from parsed source files."""

    def __init__(self) -> None:
        """Initialize the graph builder."""
        self.graph = DependencyGraph()
        self._file_symbols: dict[str, FileSymbols] = {}
        # Maps symbol names to list of node_ids (handles name collisions)
        self._symbol_index: dict[str, list[str]] = defaultdict(list)
        # Maps qualified names (file_path:symbol_name) to node_id for precise lookup
        self._qualified_index: dict[str, str] = {}

    def add_file(self, file_path: str, language: Language, source_code: str | bytes) -> None:
        """Add a file to the graph.

        Args:
            file_path: Path to the source file.
            language: The programming language of the file.
            source_code: The source code content.
        """
        extractor = SymbolExtractor(language)
        file_symbols = extractor.extract_from_source(source_code, file_path)
        self._file_symbols[file_path] = file_symbols

        # Add file node
        file_node = GraphNode(
            id=file_path,
            node_type=NodeType.FILE,
            name=file_path.split("/")[-1],
            file_path=file_path,
        )
        self.graph.add_node(file_node)

        # Add symbols from the file
        self._add_symbols_from_file(file_symbols)

    def add_file_symbols(self, file_symbols: FileSymbols) -> None:
        """Add pre-extracted file symbols to the graph.

        Args:
            file_symbols: The extracted symbols from a file.
        """
        self._file_symbols[file_symbols.file_path] = file_symbols

        # Add file node
        file_node = GraphNode(
            id=file_symbols.file_path,
            node_type=NodeType.FILE,
            name=file_symbols.file_path.split("/")[-1],
            file_path=file_symbols.file_path,
        )
        self.graph.add_node(file_node)

        # Add symbols from the file
        self._add_symbols_from_file(file_symbols)

    def _add_symbols_from_file(self, file_symbols: FileSymbols) -> None:
        """Add all symbols from a file to the graph."""
        file_path = file_symbols.file_path

        # Add functions
        for func in file_symbols.functions:
            node_id = self._make_node_id(file_path, func.name)
            node = GraphNode(
                id=node_id,
                node_type=NodeType.FUNCTION,
                name=func.name,
                file_path=file_path,
                start_line=func.start_line,
                end_line=func.end_line,
                signature=func.signature,
            )
            self.graph.add_node(node)
            self._symbol_index[func.name].append(node_id)
            self._qualified_index[f"{file_path}:{func.name}"] = node_id

            # Add CONTAINS edge from file to function
            self.graph.add_edge(GraphEdge(
                source_id=file_path,
                target_id=node_id,
                edge_type=EdgeType.CONTAINS,
            ))

        # Add classes
        for cls in file_symbols.classes:
            class_node_id = self._make_node_id(file_path, cls.name)
            class_node = GraphNode(
                id=class_node_id,
                node_type=NodeType.CLASS,
                name=cls.name,
                file_path=file_path,
                start_line=cls.start_line,
                end_line=cls.end_line,
                signature=cls.signature,
            )
            self.graph.add_node(class_node)
            self._symbol_index[cls.name].append(class_node_id)
            self._qualified_index[f"{file_path}:{cls.name}"] = class_node_id

            # Add CONTAINS edge from file to class
            self.graph.add_edge(GraphEdge(
                source_id=file_path,
                target_id=class_node_id,
                edge_type=EdgeType.CONTAINS,
            ))

            # Add methods
            for method in cls.methods:
                method_node_id = self._make_node_id(file_path, cls.name, method.name)
                method_node = GraphNode(
                    id=method_node_id,
                    node_type=NodeType.METHOD,
                    name=method.name,
                    file_path=file_path,
                    start_line=method.start_line,
                    end_line=method.end_line,
                    signature=method.signature,
                )
                self.graph.add_node(method_node)
                qualified_method = f"{cls.name}.{method.name}"
                self._symbol_index[qualified_method].append(method_node_id)
                self._qualified_index[f"{file_path}:{qualified_method}"] = method_node_id

                # Add CONTAINS edge from class to method
                self.graph.add_edge(GraphEdge(
                    source_id=class_node_id,
                    target_id=method_node_id,
                    edge_type=EdgeType.CONTAINS,
                ))

        # Add variables
        for var in file_symbols.variables:
            node_id = self._make_node_id(file_path, var.name)
            node = GraphNode(
                id=node_id,
                node_type=NodeType.VARIABLE,
                name=var.name,
                file_path=file_path,
                start_line=var.start_line,
                end_line=var.end_line,
            )
            self.graph.add_node(node)
            self._symbol_index[var.name].append(node_id)
            self._qualified_index[f"{file_path}:{var.name}"] = node_id

            # Add CONTAINS edge from file to variable
            self.graph.add_edge(GraphEdge(
                source_id=file_path,
                target_id=node_id,
                edge_type=EdgeType.CONTAINS,
            ))

    def build_edges(self) -> None:
        """Build all dependency edges after files have been added.

        This should be called after all files have been added to resolve
        cross-file dependencies.
        """
        for file_path, file_symbols in self._file_symbols.items():
            self._build_import_edges(file_path, file_symbols)
            self._build_inheritance_edges(file_path, file_symbols)
            self._build_call_edges(file_path, file_symbols)

    def _build_import_edges(self, file_path: str, file_symbols: FileSymbols) -> None:
        """Build IMPORTS edges for a file."""
        for imp in file_symbols.imports:
            # Try to resolve the import to a known file/module
            target_id = self._resolve_import(imp, file_symbols.language)
            if target_id:
                self.graph.add_edge(GraphEdge(
                    source_id=file_path,
                    target_id=target_id,
                    edge_type=EdgeType.IMPORTS,
                    metadata={"module": imp.module_path},
                ))

    def _build_inheritance_edges(self, file_path: str, file_symbols: FileSymbols) -> None:
        """Build INHERITS_FROM and IMPLEMENTS edges for classes."""
        for cls in file_symbols.classes:
            class_node_id = self._make_node_id(file_path, cls.name)

            # Add inheritance edges
            for base in cls.bases:
                base_id = self._resolve_symbol(base, context_file=file_path)
                if base_id:
                    self.graph.add_edge(GraphEdge(
                        source_id=class_node_id,
                        target_id=base_id,
                        edge_type=EdgeType.INHERITS_FROM,
                    ))

            # Add interface implementation edges
            for interface in cls.interfaces:
                interface_id = self._resolve_symbol(interface, context_file=file_path)
                if interface_id:
                    self.graph.add_edge(GraphEdge(
                        source_id=class_node_id,
                        target_id=interface_id,
                        edge_type=EdgeType.IMPLEMENTS,
                    ))

    def _build_call_edges(self, file_path: str, file_symbols: FileSymbols) -> None:
        """Build CALLS edges based on static analysis.

        Note: This is a simplified implementation that tracks function calls
        found in function bodies. A full implementation would require more
        sophisticated static analysis.
        """
        # For now, we'll extract call edges from the CST during symbol extraction
        # This would require extending the symbol extraction to track calls
        pass

    def _resolve_import(self, imp: ImportInfo, language: Language) -> str | None:
        """Resolve an import to a known file or module in the graph.

        Args:
            imp: The import information.
            language: The programming language.

        Returns:
            The node ID of the imported module/file, or None if not found.
        """
        # Try to find a matching file by module path
        module_path = imp.module_path

        # Python-style module resolution
        if language == Language.PYTHON:
            # Convert module.path to module/path.py
            possible_paths = [
                module_path.replace(".", "/") + ".py",
                module_path.replace(".", "/") + "/__init__.py",
            ]
            for path_suffix in possible_paths:
                for file_path in self._file_symbols:
                    if file_path.endswith(path_suffix):
                        return file_path

        # JavaScript/TypeScript resolution
        elif language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX):
            # Handle relative and absolute imports
            for file_path in self._file_symbols:
                if module_path in file_path:
                    return file_path

        return None

    def _resolve_symbol(
        self, symbol_name: str, context_file: str | None = None
    ) -> str | None:
        """Resolve a symbol name to a node ID.

        Uses a multi-step resolution strategy:
        1. Try qualified name lookup (file_path:symbol_name) if context provided
        2. Try direct symbol index lookup
        3. For ambiguous matches, prefer symbols from the same file as context
        4. Fall back to the first registered symbol

        Args:
            symbol_name: The symbol name to resolve.
            context_file: Optional file path for disambiguation.

        Returns:
            The node ID if found, None otherwise.
        """
        # Try qualified index first if we have context
        if context_file:
            qualified_key = f"{context_file}:{symbol_name}"
            if qualified_key in self._qualified_index:
                return self._qualified_index[qualified_key]

        # Check direct symbol index
        if symbol_name in self._symbol_index:
            candidates = self._symbol_index[symbol_name]
            if candidates:
                # If only one candidate, return it
                if len(candidates) == 1:
                    return candidates[0]

                # Multiple candidates - try to disambiguate
                if context_file:
                    # Prefer symbols from the same file
                    for node_id in candidates:
                        if node_id.startswith(context_file + ":"):
                            return node_id

                # Return the first one (first registered)
                return candidates[0]

        # Check for qualified names (ClassName.method_name)
        parts = symbol_name.split(".")
        if len(parts) > 1:
            for i in range(len(parts)):
                partial = ".".join(parts[i:])
                if partial in self._symbol_index:
                    candidates = self._symbol_index[partial]
                    if candidates:
                        if len(candidates) == 1:
                            return candidates[0]
                        if context_file:
                            for node_id in candidates:
                                if node_id.startswith(context_file + ":"):
                                    return node_id
                        return candidates[0]

        return None

    def _make_node_id(self, file_path: str, *parts: str) -> str:
        """Create a unique node ID from file path and symbol parts.

        Args:
            file_path: The file path.
            *parts: Symbol name parts (e.g., class name, method name).

        Returns:
            A unique node ID string.
        """
        if parts:
            return f"{file_path}:{'.'.join(parts)}"
        return file_path

    def get_file_symbols(self, file_path: str) -> FileSymbols | None:
        """Get the extracted symbols for a file.

        Args:
            file_path: The file path.

        Returns:
            The FileSymbols if the file has been added, None otherwise.
        """
        return self._file_symbols.get(file_path)


class CallGraphExtractor:
    """Extracts function call relationships from source code."""

    def __init__(self, language: Language) -> None:
        """Initialize the call graph extractor.

        Args:
            language: The programming language to analyze.
        """
        self.language = language
        self.parser = CSTParser(language)

    def extract_calls(
        self, source_code: str | bytes, file_path: str = ""
    ) -> list[tuple[str, str, int]]:
        """Extract function calls from source code.

        Args:
            source_code: The source code to analyze.
            file_path: Path to the source file.

        Returns:
            List of (caller, callee, line_number) tuples.
        """
        if isinstance(source_code, str):
            source_bytes = source_code.encode("utf-8")
        else:
            source_bytes = source_code

        tree = self.parser.parse(source_bytes)
        calls: list[tuple[str, str, int]] = []

        # Find all function/method definitions and their calls
        current_scope = ""
        self._extract_calls_recursive(
            tree.root_node, source_bytes, current_scope, calls
        )

        return calls

    def _extract_calls_recursive(
        self,
        node,
        source: bytes,
        current_scope: str,
        calls: list[tuple[str, str, int]],
    ) -> None:
        """Recursively extract calls from the AST."""
        # Track scope changes
        new_scope = current_scope

        if self._is_scope_node(node):
            scope_name = self._get_scope_name(node, source)
            if scope_name:
                new_scope = f"{current_scope}.{scope_name}" if current_scope else scope_name

        # Check for call expressions
        if self._is_call_node(node):
            callee = self._get_callee_name(node, source)
            if callee and current_scope:
                calls.append((current_scope, callee, node.start_point[0]))

        # Recurse into children
        for child in node.children:
            self._extract_calls_recursive(child, source, new_scope, calls)

    def _is_scope_node(self, node) -> bool:
        """Check if a node defines a new scope (function/method/class)."""
        scope_types = {
            Language.PYTHON: {"function_definition", "class_definition"},
            Language.JAVASCRIPT: {"function_declaration", "class_declaration", "method_definition"},
            Language.TYPESCRIPT: {"function_declaration", "class_declaration", "method_definition"},
            Language.TSX: {"function_declaration", "class_declaration", "method_definition"},
            Language.GO: {"function_declaration", "method_declaration"},
            Language.JAVA: {"method_declaration", "class_declaration"},
            Language.RUST: {"function_item", "impl_item"},
        }
        return node.type in scope_types.get(self.language, set())

    def _get_scope_name(self, node, source: bytes) -> str | None:
        """Get the name of a scope-defining node."""
        name_node = node.child_by_field_name("name")
        if name_node:
            return source[name_node.start_byte:name_node.end_byte].decode("utf-8")
        return None

    def _is_call_node(self, node) -> bool:
        """Check if a node is a function call."""
        call_types = {
            Language.PYTHON: {"call"},
            Language.JAVASCRIPT: {"call_expression"},
            Language.TYPESCRIPT: {"call_expression"},
            Language.TSX: {"call_expression"},
            Language.GO: {"call_expression"},
            Language.JAVA: {"method_invocation"},
            Language.RUST: {"call_expression"},
        }
        return node.type in call_types.get(self.language, set())

    def _get_callee_name(self, node, source: bytes) -> str | None:
        """Get the name of the called function."""
        # Get the function being called
        func_node = node.child_by_field_name("function")
        if func_node:
            return source[func_node.start_byte:func_node.end_byte].decode("utf-8")

        # Java uses different field name
        if self.language == Language.JAVA:
            name_node = node.child_by_field_name("name")
            if name_node:
                return source[name_node.start_byte:name_node.end_byte].decode("utf-8")

        # Fall back to first child for some languages
        for child in node.children:
            if child.type in ("identifier", "member_expression", "attribute"):
                return source[child.start_byte:child.end_byte].decode("utf-8")

        return None
