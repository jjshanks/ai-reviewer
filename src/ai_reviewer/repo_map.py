"""Repository Map generation and serialization.

This module provides the main interface for generating compressed,
structure-aware representations of codebases for LLM consumption.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from .cst_parser import Language, detect_language
from .graph import DependencyGraph, EdgeType, GraphBuilder
from .ranking import PageRankScorer, RankedNode, RankingConfig, TokenBudgetSelector
from .symbols import ClassSymbol, FileSymbols, FunctionSymbol


@dataclass
class RepoMapConfig:
    """Configuration for repository map generation."""

    # Token budget for the map
    max_tokens: int = 15000

    # Ranking configuration
    ranking_config: RankingConfig = field(default_factory=RankingConfig)

    # File filtering
    include_patterns: list[str] = field(default_factory=lambda: [
        "*.py", "*.js", "*.ts", "*.tsx", "*.go", "*.java", "*.rs"
    ])
    exclude_patterns: list[str] = field(default_factory=lambda: [
        "**/node_modules/**", "**/__pycache__/**", "**/venv/**",
        "**/dist/**", "**/build/**", "**/.git/**", "**/vendor/**",
    ])

    # Symbol inclusion
    include_private_symbols: bool = False
    include_fields: bool = True
    include_methods: bool = True
    max_methods_per_class: int = 10

    # Output format
    indent_xml: bool = True


@dataclass
class FileInfo:
    """Information about a file in the repository map."""

    path: str
    rank: float
    language: Language
    symbols: FileSymbols


class RepositoryMap:
    """Generates and manages a compressed repository map for LLM consumption.

    The repository map serves as a "GPS" for code navigation, providing
    a structure-aware view of the codebase that fits within context limits.
    """

    def __init__(self, config: RepoMapConfig | None = None) -> None:
        """Initialize the repository map.

        Args:
            config: Configuration options for map generation.
        """
        self.config = config or RepoMapConfig()
        self._graph_builder = GraphBuilder()
        self._scorer: PageRankScorer | None = None
        self._files: dict[str, FileInfo] = {}
        self._ranked_files: list[FileInfo] | None = None

    @property
    def graph(self) -> DependencyGraph:
        """Get the underlying dependency graph."""
        return self._graph_builder.graph

    def add_file(
        self,
        file_path: str,
        source_code: str | bytes | None = None,
    ) -> bool:
        """Add a file to the repository map.

        Args:
            file_path: Path to the source file.
            source_code: Optional source code (reads from disk if not provided).

        Returns:
            True if the file was added, False if language not supported.
        """
        language = detect_language(file_path)
        if language is None:
            return False

        if source_code is None:
            with open(file_path, "rb") as f:
                source_code = f.read()

        # Extract symbols and add to graph
        self._graph_builder.add_file(file_path, language, source_code)

        # Store file info
        file_symbols = self._graph_builder.get_file_symbols(file_path)
        if file_symbols:
            self._files[file_path] = FileInfo(
                path=file_path,
                rank=0.0,  # Will be computed later
                language=language,
                symbols=file_symbols,
            )

        # Invalidate cached ranking
        self._scorer = None
        self._ranked_files = None

        return True

    def add_directory(
        self,
        directory: str,
        recursive: bool = True,
    ) -> int:
        """Add all supported files from a directory.

        Args:
            directory: Path to the directory.
            recursive: Whether to recursively scan subdirectories.

        Returns:
            Number of files added.
        """
        added = 0
        dir_path = Path(directory)

        pattern = "**/*" if recursive else "*"
        for file_path in dir_path.glob(pattern):
            if not file_path.is_file():
                continue

            # Check if file matches include patterns
            if not self._matches_patterns(file_path, self.config.include_patterns):
                continue

            # Check if file matches exclude patterns
            if self._matches_patterns(file_path, self.config.exclude_patterns):
                continue

            if self.add_file(str(file_path)):
                added += 1

        return added

    def _matches_patterns(self, file_path: Path, patterns: list[str]) -> bool:
        """Check if a file path matches any of the given patterns."""
        for pattern in patterns:
            if file_path.match(pattern):
                return True
        return False

    def build(self, diff_files: list[str] | None = None) -> None:
        """Build the repository map with ranking.

        This should be called after all files have been added and before
        generating output.

        Args:
            diff_files: List of files that changed (for boosting).
        """
        # Build dependency edges
        self._graph_builder.build_edges()

        # Compute PageRank scores
        self._scorer = PageRankScorer(self.graph, self.config.ranking_config)
        ranks = self._scorer.compute_ranks(diff_files=diff_files)

        # Update file ranks
        for file_path, file_info in self._files.items():
            file_info.rank = ranks.get(file_path, 0.0)

        # Sort files by rank
        self._ranked_files = sorted(
            self._files.values(),
            key=lambda f: f.rank,
            reverse=True,
        )

    def to_xml(self, pretty: bool | None = None) -> str:
        """Generate XML representation of the repository map.

        Args:
            pretty: Whether to indent the XML (defaults to config setting).

        Returns:
            XML string representation of the map.
        """
        if self._ranked_files is None:
            self.build()

        if pretty is None:
            pretty = self.config.indent_xml

        # Create root element
        root = ET.Element("repository_map")

        # Use token budget selector to choose what to include
        selector = TokenBudgetSelector(max_tokens=self.config.max_tokens)

        if self._scorer:
            file_symbols = selector.select_files_with_symbols(
                self._scorer,
                max_files=50,
                symbols_per_file=self.config.max_methods_per_class,
            )
        else:
            file_symbols = {}

        # Add files in rank order
        for file_info in self._ranked_files or []:
            if file_info.path not in file_symbols:
                continue

            file_elem = ET.SubElement(root, "file")
            file_elem.set("path", file_info.path)
            file_elem.set("rank", f"{file_info.rank:.2f}")

            # Add classes
            for cls in file_info.symbols.classes:
                self._add_class_element(file_elem, cls, file_symbols.get(file_info.path, []))

            # Add top-level functions
            for func in file_info.symbols.functions:
                if self._should_include_symbol(func):
                    self._add_function_element(file_elem, func)

        # Convert to string
        if pretty:
            self._indent_xml(root)

        return ET.tostring(root, encoding="unicode")

    def _add_class_element(
        self,
        parent: ET.Element,
        cls: ClassSymbol,
        ranked_symbols: list[RankedNode],
    ) -> None:
        """Add a class element to the XML."""
        if not self._should_include_symbol(cls):
            return

        class_elem = ET.SubElement(parent, "class")
        class_elem.set("name", cls.name)

        if cls.bases:
            class_elem.set("inherits", ", ".join(cls.bases))

        if cls.interfaces:
            class_elem.set("implements", ", ".join(cls.interfaces))

        # Add fields
        if self.config.include_fields:
            for fld in cls.fields:
                if self._should_include_symbol(fld):
                    field_elem = ET.SubElement(class_elem, "field")
                    if fld.type_annotation:
                        field_elem.set("name", f"{fld.name}: {fld.type_annotation}")
                    else:
                        field_elem.set("name", fld.name)

        # Add methods (limited by config)
        if self.config.include_methods:
            method_count = 0
            for method in cls.methods:
                if method_count >= self.config.max_methods_per_class:
                    break
                if self._should_include_symbol(method):
                    method_elem = ET.SubElement(class_elem, "method")
                    method_elem.set("signature", method.signature)
                    method_count += 1

    def _add_function_element(self, parent: ET.Element, func: FunctionSymbol) -> None:
        """Add a function element to the XML."""
        func_elem = ET.SubElement(parent, "function")
        func_elem.set("signature", func.signature)

    def _should_include_symbol(self, symbol) -> bool:
        """Check if a symbol should be included based on config."""
        if not self.config.include_private_symbols:
            from .symbols import Visibility
            if hasattr(symbol, "visibility") and symbol.visibility == Visibility.PRIVATE:
                return False
        return True

    def _indent_xml(self, elem: ET.Element, level: int = 0) -> None:
        """Add indentation to XML elements for pretty printing."""
        indent = "\n" + "  " * level
        if len(elem):
            if not elem.text or not elem.text.strip():
                elem.text = indent + "  "
            if not elem.tail or not elem.tail.strip():
                elem.tail = indent
            for child in elem:
                self._indent_xml(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = indent
        else:
            if level and (not elem.tail or not elem.tail.strip()):
                elem.tail = indent

    def to_dict(self) -> dict:
        """Generate dictionary representation of the repository map.

        Returns:
            Dictionary with the map structure.
        """
        if self._ranked_files is None:
            self.build()

        result = {
            "files": [],
        }

        for file_info in self._ranked_files or []:
            file_data = {
                "path": file_info.path,
                "rank": file_info.rank,
                "language": file_info.language.value,
                "classes": [],
                "functions": [],
            }

            for cls in file_info.symbols.classes:
                if self._should_include_symbol(cls):
                    class_data = {
                        "name": cls.name,
                        "signature": cls.signature,
                        "bases": cls.bases,
                        "interfaces": cls.interfaces,
                        "methods": [
                            m.signature for m in cls.methods
                            if self._should_include_symbol(m)
                        ],
                        "fields": [
                            f.name for f in cls.fields
                            if self._should_include_symbol(f)
                        ],
                    }
                    file_data["classes"].append(class_data)

            for func in file_info.symbols.functions:
                if self._should_include_symbol(func):
                    file_data["functions"].append({
                        "name": func.name,
                        "signature": func.signature,
                    })

            result["files"].append(file_data)

        return result

    def get_context_for_files(
        self,
        file_paths: list[str],
        include_neighbors: bool = True,
        max_hops: int = 1,
    ) -> str:
        """Get focused context for specific files.

        This generates a smaller map focused on the given files and
        their immediate dependencies.

        Args:
            file_paths: List of file paths to focus on.
            include_neighbors: Whether to include neighboring files.
            max_hops: Maximum number of hops for neighbor inclusion.

        Returns:
            XML string with focused context.
        """
        if self._ranked_files is None:
            self.build()

        # Get relevant files
        relevant_files: set[str] = set(file_paths)

        if include_neighbors:
            for file_path in file_paths:
                neighbors = self.graph.get_connected_component(file_path, max_hops)
                relevant_files.update(neighbors)

        # Filter ranked files to only include relevant ones
        focused_files = [f for f in self._ranked_files or [] if f.path in relevant_files]

        # Generate XML for focused files
        root = ET.Element("repository_map")
        root.set("focus", ", ".join(file_paths))

        for file_info in focused_files:
            file_elem = ET.SubElement(root, "file")
            file_elem.set("path", file_info.path)
            file_elem.set("rank", f"{file_info.rank:.2f}")

            for cls in file_info.symbols.classes:
                self._add_class_element(file_elem, cls, [])

            for func in file_info.symbols.functions:
                if self._should_include_symbol(func):
                    self._add_function_element(file_elem, func)

        self._indent_xml(root)
        return ET.tostring(root, encoding="unicode")

    def get_file_rank(self, file_path: str) -> float:
        """Get the rank of a specific file.

        Args:
            file_path: Path to the file.

        Returns:
            The file's rank score (0.0 if not found).
        """
        file_info = self._files.get(file_path)
        return file_info.rank if file_info else 0.0

    def get_top_files(self, n: int = 20) -> list[str]:
        """Get the paths of the top-ranked files.

        Args:
            n: Number of files to return.

        Returns:
            List of file paths sorted by rank.
        """
        if self._ranked_files is None:
            self.build()

        return [f.path for f in (self._ranked_files or [])[:n]]

    def get_dependencies(self, file_path: str) -> dict[str, list[str]]:
        """Get the dependencies of a file.

        Args:
            file_path: Path to the file.

        Returns:
            Dictionary with 'imports', 'imported_by', 'calls', 'called_by' lists.
        """
        result = {
            "imports": [],
            "imported_by": [],
            "calls": [],
            "called_by": [],
        }

        # Get outgoing edges (what this file depends on)
        for edge in self.graph.get_outgoing_edges(file_path):
            if edge.edge_type == EdgeType.IMPORTS:
                result["imports"].append(edge.target_id)
            elif edge.edge_type == EdgeType.CALLS:
                result["calls"].append(edge.target_id)

        # Get incoming edges (what depends on this file)
        for edge in self.graph.get_incoming_edges(file_path):
            if edge.edge_type == EdgeType.IMPORTS:
                result["imported_by"].append(edge.source_id)
            elif edge.edge_type == EdgeType.CALLS:
                result["called_by"].append(edge.source_id)

        return result

    def stats(self) -> dict[str, int]:
        """Get statistics about the repository map.

        Returns:
            Dictionary with counts of files, classes, functions, etc.
        """
        stats = {
            "files": len(self._files),
            "classes": 0,
            "functions": 0,
            "methods": 0,
            "imports": 0,
            "nodes": self.graph.node_count(),
            "edges": self.graph.edge_count(),
        }

        for file_info in self._files.values():
            stats["classes"] += len(file_info.symbols.classes)
            stats["functions"] += len(file_info.symbols.functions)
            stats["imports"] += len(file_info.symbols.imports)
            for cls in file_info.symbols.classes:
                stats["methods"] += len(cls.methods)

        return stats


def generate_repo_map(
    directory: str,
    diff_files: list[str] | None = None,
    config: RepoMapConfig | None = None,
) -> str:
    """Convenience function to generate a repository map for a directory.

    Args:
        directory: Path to the repository root.
        diff_files: Optional list of changed files to boost.
        config: Optional configuration.

    Returns:
        XML string representation of the repository map.
    """
    repo_map = RepositoryMap(config)
    repo_map.add_directory(directory)
    repo_map.build(diff_files=diff_files)
    return repo_map.to_xml()
