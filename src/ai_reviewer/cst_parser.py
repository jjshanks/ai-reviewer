"""Concrete Syntax Tree parser using tree-sitter."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language as TSLanguage
from tree_sitter import Node, Parser, Tree


class Language(Enum):
    """Supported programming languages."""

    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    TSX = "tsx"
    GO = "go"
    JAVA = "java"
    RUST = "rust"


# Language to tree-sitter language mapping
_LANGUAGE_MAPPING: dict[Language, TSLanguage] = {
    Language.PYTHON: TSLanguage(tree_sitter_python.language()),
    Language.JAVASCRIPT: TSLanguage(tree_sitter_javascript.language()),
    Language.TYPESCRIPT: TSLanguage(tree_sitter_typescript.language_typescript()),
    Language.TSX: TSLanguage(tree_sitter_typescript.language_tsx()),
    Language.GO: TSLanguage(tree_sitter_go.language()),
    Language.JAVA: TSLanguage(tree_sitter_java.language()),
    Language.RUST: TSLanguage(tree_sitter_rust.language()),
}

# File extension to language mapping
EXTENSION_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JAVASCRIPT,
    ".mjs": Language.JAVASCRIPT,
    ".cjs": Language.JAVASCRIPT,
    ".ts": Language.TYPESCRIPT,
    ".tsx": Language.TSX,
    ".go": Language.GO,
    ".java": Language.JAVA,
    ".rs": Language.RUST,
}


@dataclass
class NodeInfo:
    """Information about a syntax tree node."""

    type: str
    text: str
    start_line: int
    end_line: int
    start_column: int
    end_column: int
    start_byte: int
    end_byte: int
    is_named: bool
    child_count: int

    @classmethod
    def from_node(cls, node: Node, source_code: bytes) -> "NodeInfo":
        """Create NodeInfo from a tree-sitter Node."""
        return cls(
            type=node.type,
            text=source_code[node.start_byte : node.end_byte].decode("utf-8"),
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            start_column=node.start_point[1],
            end_column=node.end_point[1],
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            is_named=node.is_named,
            child_count=node.child_count,
        )


class CSTParser:
    """Parser for generating Concrete Syntax Trees from source code."""

    def __init__(self, language: Language) -> None:
        """Initialize the parser for a specific language.

        Args:
            language: The programming language to parse.
        """
        self._language = language
        self._parser = Parser(language=_LANGUAGE_MAPPING[language])

    @property
    def language(self) -> Language:
        """Get the configured language."""
        return self._language

    def parse(self, source_code: str | bytes) -> Tree:
        """Parse source code into a Concrete Syntax Tree.

        Args:
            source_code: The source code to parse (string or bytes).

        Returns:
            The parsed tree-sitter Tree.
        """
        if isinstance(source_code, str):
            source_code = source_code.encode("utf-8")
        return self._parser.parse(source_code)

    def parse_file(self, file_path: str) -> Tree:
        """Parse a file into a Concrete Syntax Tree.

        Args:
            file_path: Path to the file to parse.

        Returns:
            The parsed tree-sitter Tree.
        """
        with open(file_path, "rb") as f:
            source_code = f.read()
        return self.parse(source_code)

    @staticmethod
    def walk_tree(node: Node) -> Iterator[Node]:
        """Walk the tree in depth-first order.

        Args:
            node: The starting node.

        Yields:
            Each node in the tree.
        """
        cursor = node.walk()

        visited_children = False
        while True:
            if not visited_children:
                yield cursor.node
                if not cursor.goto_first_child():
                    visited_children = True
            elif cursor.goto_next_sibling():
                visited_children = False
            elif not cursor.goto_parent():
                break

    @staticmethod
    def get_node_info(node: Node, source_code: bytes) -> NodeInfo:
        """Get detailed information about a node.

        Args:
            node: The tree-sitter node.
            source_code: The original source code as bytes.

        Returns:
            NodeInfo with details about the node.
        """
        return NodeInfo.from_node(node, source_code)

    @staticmethod
    def find_nodes_by_type(node: Node, node_type: str) -> list[Node]:
        """Find all nodes of a specific type.

        Args:
            node: The root node to search from.
            node_type: The type of nodes to find.

        Returns:
            List of matching nodes.
        """
        return [n for n in CSTParser.walk_tree(node) if n.type == node_type]

    @staticmethod
    def find_named_nodes(node: Node) -> list[Node]:
        """Find all named nodes in the tree.

        Args:
            node: The root node to search from.

        Returns:
            List of named nodes.
        """
        return [n for n in CSTParser.walk_tree(node) if n.is_named]

    @staticmethod
    def get_function_definitions(node: Node, language: Language) -> list[Node]:
        """Get all function/method definitions in the tree.

        Args:
            node: The root node to search from.
            language: The language to determine function node types.

        Returns:
            List of function definition nodes.
        """
        function_types = {
            Language.PYTHON: ["function_definition"],
            Language.JAVASCRIPT: ["function_declaration", "function_expression", "arrow_function"],
            Language.TYPESCRIPT: ["function_declaration", "function_expression", "arrow_function"],
            Language.TSX: ["function_declaration", "function_expression", "arrow_function"],
            Language.GO: ["function_declaration", "method_declaration"],
            Language.JAVA: ["method_declaration", "constructor_declaration"],
            Language.RUST: ["function_item"],
        }

        types = function_types.get(language, [])
        return [n for n in CSTParser.walk_tree(node) if n.type in types]

    @staticmethod
    def get_class_definitions(node: Node, language: Language) -> list[Node]:
        """Get all class definitions in the tree.

        Args:
            node: The root node to search from.
            language: The language to determine class node types.

        Returns:
            List of class definition nodes.
        """
        class_types = {
            Language.PYTHON: ["class_definition"],
            Language.JAVASCRIPT: ["class_declaration"],
            Language.TYPESCRIPT: ["class_declaration"],
            Language.TSX: ["class_declaration"],
            Language.GO: ["type_declaration"],  # Go uses type declarations for struct types
            Language.JAVA: ["class_declaration", "interface_declaration"],
            Language.RUST: ["struct_item", "impl_item"],
        }

        types = class_types.get(language, [])
        return [n for n in CSTParser.walk_tree(node) if n.type in types]

    def pretty_print_tree(self, node: Node, source_code: bytes, indent: int = 0) -> str:
        """Generate a pretty-printed string representation of the tree.

        Args:
            node: The root node to print.
            source_code: The original source code as bytes.
            indent: Current indentation level.

        Returns:
            Pretty-printed tree string.
        """
        lines = []
        prefix = "  " * indent
        node_text = source_code[node.start_byte : node.end_byte].decode("utf-8")

        # Truncate long text
        if len(node_text) > 50:
            node_text = node_text[:47] + "..."
        node_text = node_text.replace("\n", "\\n")

        lines.append(f"{prefix}{node.type}: {repr(node_text)}")

        for child in node.children:
            lines.append(self.pretty_print_tree(child, source_code, indent + 1))

        return "\n".join(lines)


def detect_language(file_path: str) -> Language | None:
    """Detect the language from a file path.

    Args:
        file_path: Path to the file.

    Returns:
        The detected Language or None if unknown.
    """
    import os

    ext = os.path.splitext(file_path)[1].lower()
    return EXTENSION_TO_LANGUAGE.get(ext)


def create_parser(file_path: str) -> CSTParser | None:
    """Create a parser based on file extension.

    Args:
        file_path: Path to the file to parse.

    Returns:
        A CSTParser configured for the file's language, or None if unsupported.
    """
    language = detect_language(file_path)
    if language is None:
        return None
    return CSTParser(language)
