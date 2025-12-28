"""AST-aware chunking (cAST) for repository mapping.

This module provides functionality for splitting large files into semantic
chunks based on AST boundaries (complete functions/classes) rather than
arbitrary line numbers, preserving semantic coherence for LLM processing.
"""

from dataclasses import dataclass

from tree_sitter import Node

from .cst_parser import CSTParser, Language, detect_language


@dataclass
class CodeChunk:
    """A semantic chunk of code."""

    content: str
    start_line: int
    end_line: int
    chunk_type: str  # "function", "class", "module_header", "statements"
    name: str | None = None
    language: Language | None = None
    file_path: str = ""
    token_estimate: int = 0

    @property
    def line_count(self) -> int:
        """Get the number of lines in the chunk."""
        return self.end_line - self.start_line + 1


@dataclass
class ChunkingConfig:
    """Configuration for AST-aware chunking."""

    # Target chunk size in tokens (approximate)
    target_chunk_tokens: int = 1500

    # Maximum chunk size in tokens
    max_chunk_tokens: int = 2000

    # Minimum chunk size (don't split smaller chunks)
    min_chunk_tokens: int = 100

    # Characters per token estimate (for code)
    chars_per_token: float = 3.5

    # Whether to keep class bodies together when possible
    keep_classes_together: bool = True

    # Whether to include context (imports, module docstring) in each chunk
    include_context: bool = True

    # Maximum lines for context section
    max_context_lines: int = 30


class ASTChunker:
    """Chunks source code based on AST boundaries."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        """Initialize the chunker.

        Args:
            config: Chunking configuration options.
        """
        self.config = config or ChunkingConfig()

    def chunk_source(
        self,
        source_code: str | bytes,
        language: Language,
        file_path: str = "",
    ) -> list[CodeChunk]:
        """Chunk source code into semantic pieces.

        Args:
            source_code: The source code to chunk.
            language: The programming language.
            file_path: Optional file path for metadata.

        Returns:
            List of CodeChunk objects.
        """
        if isinstance(source_code, bytes):
            source_bytes = source_code
            source_str = source_code.decode("utf-8")
        else:
            source_str = source_code
            source_bytes = source_code.encode("utf-8")

        parser = CSTParser(language)
        tree = parser.parse(source_bytes)

        chunks: list[CodeChunk] = []
        lines = source_str.split("\n")

        # Extract context (imports, module docstring)
        context_chunk = self._extract_context(tree.root_node, source_bytes, language, file_path)
        if context_chunk:
            chunks.append(context_chunk)

        # Get top-level definitions
        top_level_nodes = self._get_top_level_definitions(tree.root_node, language)

        for node in top_level_nodes:
            node_chunks = self._chunk_node(node, source_bytes, language, file_path, lines)
            chunks.extend(node_chunks)

        # Handle remaining statements not covered by definitions
        remaining = self._extract_remaining_statements(
            tree.root_node, source_bytes, top_level_nodes, language, file_path, lines
        )
        if remaining:
            chunks.extend(remaining)

        return chunks

    def chunk_file(self, file_path: str) -> list[CodeChunk]:
        """Chunk a file into semantic pieces.

        Args:
            file_path: Path to the file.

        Returns:
            List of CodeChunk objects.
        """
        language = detect_language(file_path)
        if not language:
            return []

        with open(file_path, "rb") as f:
            source_code = f.read()

        return self.chunk_source(source_code, language, file_path)

    def _extract_context(
        self,
        root: Node,
        source: bytes,
        language: Language,
        file_path: str,
    ) -> CodeChunk | None:
        """Extract imports and module-level context as a chunk."""
        context_lines: list[int] = []

        # Find import statements and module docstrings
        for child in root.children:
            if self._is_import_node(child, language):
                for line in range(child.start_point[0], child.end_point[0] + 1):
                    context_lines.append(line)
            elif self._is_docstring_node(child, language):
                for line in range(child.start_point[0], child.end_point[0] + 1):
                    context_lines.append(line)

        if not context_lines:
            return None

        # Limit context size
        context_lines = sorted(set(context_lines))
        if len(context_lines) > self.config.max_context_lines:
            context_lines = context_lines[: self.config.max_context_lines]

        start_line = min(context_lines)
        end_line = max(context_lines)

        # Get the actual content
        content = source[
            self._line_to_byte(source, start_line) : self._line_to_byte(source, end_line + 1)
        ].decode("utf-8")

        return CodeChunk(
            content=content,
            start_line=start_line,
            end_line=end_line,
            chunk_type="module_header",
            language=language,
            file_path=file_path,
            token_estimate=self._estimate_tokens(content),
        )

    def _get_top_level_definitions(self, root: Node, language: Language) -> list[Node]:
        """Get all top-level function and class definitions."""
        definitions: list[Node] = []

        def_types = self._get_definition_types(language)

        for child in root.children:
            if child.type in def_types:
                definitions.append(child)
            # Also check for decorated definitions
            elif child.type == "decorated_definition":
                for subchild in child.children:
                    if subchild.type in def_types:
                        definitions.append(child)  # Include the decorator
                        break

        return definitions

    def _get_definition_types(self, language: Language) -> set[str]:
        """Get the AST node types for definitions in a language."""
        return {
            Language.PYTHON: {
                "function_definition",
                "class_definition",
                "async_function_definition",
            },
            Language.JAVASCRIPT: {
                "function_declaration",
                "class_declaration",
                "export_statement",
            },
            Language.TYPESCRIPT: {
                "function_declaration",
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "export_statement",
            },
            Language.TSX: {
                "function_declaration",
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "export_statement",
            },
            Language.GO: {
                "function_declaration",
                "method_declaration",
                "type_declaration",
            },
            Language.JAVA: {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
            },
            Language.RUST: {
                "function_item",
                "struct_item",
                "enum_item",
                "impl_item",
                "trait_item",
            },
        }.get(language, set())

    def _chunk_node(
        self,
        node: Node,
        source: bytes,
        language: Language,
        file_path: str,
        lines: list[str],
    ) -> list[CodeChunk]:
        """Chunk a single AST node (function or class)."""
        content = source[node.start_byte : node.end_byte].decode("utf-8")
        token_estimate = self._estimate_tokens(content)

        # If the node fits within target size, return as single chunk
        if token_estimate <= self.config.target_chunk_tokens:
            chunk_type = self._get_chunk_type(node, language)
            name = self._get_node_name(node, source)

            return [
                CodeChunk(
                    content=content,
                    start_line=node.start_point[0],
                    end_line=node.end_point[0],
                    chunk_type=chunk_type,
                    name=name,
                    language=language,
                    file_path=file_path,
                    token_estimate=token_estimate,
                )
            ]

        # Node is too large, need to split
        if self._is_class_node(node, language):
            return self._chunk_class(node, source, language, file_path, lines)
        else:
            # For functions, we can try to split by logical blocks
            return self._chunk_large_function(node, source, language, file_path, lines)

    def _chunk_class(
        self,
        class_node: Node,
        source: bytes,
        language: Language,
        file_path: str,
        lines: list[str],
    ) -> list[CodeChunk]:
        """Chunk a class definition by its methods."""
        chunks: list[CodeChunk] = []
        name = self._get_node_name(class_node, source)

        # Get class signature (without body)
        signature_end = self._find_class_body_start(class_node, language)
        if signature_end:
            signature = source[class_node.start_byte : signature_end].decode("utf-8")
        else:
            signature = name or ""

        # Get body node
        body_node = self._get_class_body(class_node, language)
        if not body_node:
            # Can't split, return as single chunk
            content = source[class_node.start_byte : class_node.end_byte].decode("utf-8")
            return [
                CodeChunk(
                    content=content,
                    start_line=class_node.start_point[0],
                    end_line=class_node.end_point[0],
                    chunk_type="class",
                    name=name,
                    language=language,
                    file_path=file_path,
                    token_estimate=self._estimate_tokens(content),
                )
            ]

        # Extract methods and chunk them
        method_types = self._get_method_types(language)
        current_chunk_content: list[str] = [signature]
        current_chunk_start = class_node.start_point[0]
        current_chunk_tokens = self._estimate_tokens(signature)
        chunk_index = 0

        for child in body_node.children:
            if child.type in method_types:
                method_content = source[child.start_byte : child.end_byte].decode("utf-8")
                method_tokens = self._estimate_tokens(method_content)

                # Check if adding this method would exceed the limit
                if (
                    current_chunk_tokens + method_tokens > self.config.target_chunk_tokens
                    and current_chunk_tokens > self.config.min_chunk_tokens
                ):
                    # Save current chunk and start new one
                    chunks.append(
                        CodeChunk(
                            content="\n".join(current_chunk_content),
                            start_line=current_chunk_start,
                            end_line=child.start_point[0] - 1,
                            chunk_type="class",
                            name=f"{name} (part {chunk_index + 1})" if name else None,
                            language=language,
                            file_path=file_path,
                            token_estimate=current_chunk_tokens,
                        )
                    )
                    chunk_index += 1
                    current_chunk_content = [f"# Continuation of class {name}"]
                    current_chunk_start = child.start_point[0]
                    current_chunk_tokens = 0

                current_chunk_content.append(method_content)
                current_chunk_tokens += method_tokens

        # Save final chunk
        if current_chunk_content:
            chunks.append(
                CodeChunk(
                    content="\n".join(current_chunk_content),
                    start_line=current_chunk_start,
                    end_line=class_node.end_point[0],
                    chunk_type="class",
                    name=f"{name} (part {chunk_index + 1})" if chunk_index > 0 and name else name,
                    language=language,
                    file_path=file_path,
                    token_estimate=current_chunk_tokens,
                )
            )

        return chunks if chunks else [
            CodeChunk(
                content=source[class_node.start_byte : class_node.end_byte].decode("utf-8"),
                start_line=class_node.start_point[0],
                end_line=class_node.end_point[0],
                chunk_type="class",
                name=name,
                language=language,
                file_path=file_path,
                token_estimate=self._estimate_tokens(
                    source[class_node.start_byte : class_node.end_byte].decode("utf-8")
                ),
            )
        ]

    def _chunk_large_function(
        self,
        func_node: Node,
        source: bytes,
        language: Language,
        file_path: str,
        lines: list[str],
    ) -> list[CodeChunk]:
        """Chunk a large function by logical blocks."""
        content = source[func_node.start_byte : func_node.end_byte].decode("utf-8")
        name = self._get_node_name(func_node, source)

        # For very large functions, split by line count as a fallback
        func_lines = content.split("\n")
        target_lines = int(
            self.config.target_chunk_tokens / (self.config.chars_per_token * 40)
        )  # Assume ~40 chars per line

        if len(func_lines) <= target_lines:
            return [
                CodeChunk(
                    content=content,
                    start_line=func_node.start_point[0],
                    end_line=func_node.end_point[0],
                    chunk_type="function",
                    name=name,
                    language=language,
                    file_path=file_path,
                    token_estimate=self._estimate_tokens(content),
                )
            ]

        chunks: list[CodeChunk] = []
        # Get function signature
        signature_lines = self._get_function_signature_lines(func_node, source, language)

        current_lines: list[str] = func_lines[:signature_lines]
        current_start = func_node.start_point[0]
        chunk_index = 0

        for i in range(signature_lines, len(func_lines)):
            current_lines.append(func_lines[i])

            if len(current_lines) >= target_lines:
                chunk_content = "\n".join(current_lines)
                chunks.append(
                    CodeChunk(
                        content=chunk_content,
                        start_line=current_start,
                        end_line=current_start + len(current_lines) - 1,
                        chunk_type="function",
                        name=f"{name} (part {chunk_index + 1})" if name else None,
                        language=language,
                        file_path=file_path,
                        token_estimate=self._estimate_tokens(chunk_content),
                    )
                )
                chunk_index += 1
                current_start = func_node.start_point[0] + i + 1
                current_lines = [f"# Continuation of {name}"]

        # Save remaining lines
        if current_lines and current_lines != [f"# Continuation of {name}"]:
            chunk_content = "\n".join(current_lines)
            chunks.append(
                CodeChunk(
                    content=chunk_content,
                    start_line=current_start,
                    end_line=func_node.end_point[0],
                    chunk_type="function",
                    name=f"{name} (part {chunk_index + 1})" if chunk_index > 0 and name else name,
                    language=language,
                    file_path=file_path,
                    token_estimate=self._estimate_tokens(chunk_content),
                )
            )

        return chunks

    def _extract_remaining_statements(
        self,
        root: Node,
        source: bytes,
        definitions: list[Node],
        language: Language,
        file_path: str,
        lines: list[str],
    ) -> list[CodeChunk]:
        """Extract statements not covered by function/class definitions."""
        # Get byte ranges covered by definitions
        covered_ranges: list[tuple[int, int]] = []
        for node in definitions:
            covered_ranges.append((node.start_byte, node.end_byte))

        # Also exclude imports (already in context)
        for child in root.children:
            if self._is_import_node(child, language):
                covered_ranges.append((child.start_byte, child.end_byte))

        # Find gaps
        remaining_chunks: list[CodeChunk] = []
        source_len = len(source)
        covered_ranges.sort()

        pos = 0
        for start, end in covered_ranges:
            if pos < start:
                # There's a gap
                gap_content = source[pos:start].decode("utf-8").strip()
                if gap_content:
                    remaining_chunks.append(
                        CodeChunk(
                            content=gap_content,
                            start_line=self._byte_to_line(source, pos),
                            end_line=self._byte_to_line(source, start),
                            chunk_type="statements",
                            language=language,
                            file_path=file_path,
                            token_estimate=self._estimate_tokens(gap_content),
                        )
                    )
            pos = max(pos, end)

        # Check for remaining content after last definition
        if pos < source_len:
            remaining_content = source[pos:].decode("utf-8").strip()
            if remaining_content:
                remaining_chunks.append(
                    CodeChunk(
                        content=remaining_content,
                        start_line=self._byte_to_line(source, pos),
                        end_line=len(lines) - 1,
                        chunk_type="statements",
                        language=language,
                        file_path=file_path,
                        token_estimate=self._estimate_tokens(remaining_content),
                    )
                )

        return remaining_chunks

    def _is_import_node(self, node: Node, language: Language) -> bool:
        """Check if a node is an import statement."""
        import_types = {
            Language.PYTHON: {"import_statement", "import_from_statement"},
            Language.JAVASCRIPT: {"import_statement"},
            Language.TYPESCRIPT: {"import_statement"},
            Language.TSX: {"import_statement"},
            Language.GO: {"import_declaration"},
            Language.JAVA: {"import_declaration"},
            Language.RUST: {"use_declaration"},
        }
        return node.type in import_types.get(language, set())

    def _is_docstring_node(self, node: Node, language: Language) -> bool:
        """Check if a node is a module docstring."""
        if language == Language.PYTHON:
            if node.type == "expression_statement":
                for child in node.children:
                    if child.type == "string":
                        return True
        return False

    def _is_class_node(self, node: Node, language: Language) -> bool:
        """Check if a node is a class definition."""
        class_types = {
            Language.PYTHON: {"class_definition"},
            Language.JAVASCRIPT: {"class_declaration"},
            Language.TYPESCRIPT: {"class_declaration"},
            Language.TSX: {"class_declaration"},
            Language.GO: {"type_declaration"},
            Language.JAVA: {"class_declaration", "interface_declaration"},
            Language.RUST: {"struct_item", "impl_item"},
        }
        return node.type in class_types.get(language, set())

    def _get_chunk_type(self, node: Node, language: Language) -> str:
        """Get the chunk type for a node."""
        if self._is_class_node(node, language):
            return "class"
        return "function"

    def _get_node_name(self, node: Node, source: bytes) -> str | None:
        """Get the name of a function or class node."""
        name_node = node.child_by_field_name("name")
        if name_node:
            return source[name_node.start_byte : name_node.end_byte].decode("utf-8")
        return None

    def _find_class_body_start(self, class_node: Node, language: Language) -> int | None:
        """Find the byte position where the class body starts."""
        body = self._get_class_body(class_node, language)
        if body:
            return body.start_byte
        return None

    def _get_class_body(self, class_node: Node, language: Language) -> Node | None:
        """Get the body node of a class."""
        body_field = {
            Language.PYTHON: "body",
            Language.JAVASCRIPT: "body",
            Language.TYPESCRIPT: "body",
            Language.TSX: "body",
            Language.JAVA: "body",
        }.get(language, "body")

        return class_node.child_by_field_name(body_field)

    def _get_method_types(self, language: Language) -> set[str]:
        """Get AST node types for method definitions."""
        return {
            Language.PYTHON: {"function_definition"},
            Language.JAVASCRIPT: {"method_definition"},
            Language.TYPESCRIPT: {"method_definition"},
            Language.TSX: {"method_definition"},
            Language.GO: {"method_declaration"},
            Language.JAVA: {"method_declaration"},
            Language.RUST: {"function_item"},
        }.get(language, set())

    def _get_function_signature_lines(
        self, func_node: Node, source: bytes, language: Language
    ) -> int:
        """Get the number of lines in a function's signature."""
        # Find the body/block node
        body = func_node.child_by_field_name("body")
        if body:
            return body.start_point[0] - func_node.start_point[0]
        return 1  # Default to 1 line

    def _estimate_tokens(self, text: str) -> int:
        """Estimate the number of tokens in text."""
        return int(len(text) / self.config.chars_per_token)

    def _line_to_byte(self, source: bytes, line: int) -> int:
        """Convert line number to byte position."""
        lines = source.split(b"\n")
        byte_pos = 0
        for i in range(min(line, len(lines))):
            byte_pos += len(lines[i]) + 1  # +1 for newline
        return byte_pos

    def _byte_to_line(self, source: bytes, byte_pos: int) -> int:
        """Convert byte position to line number."""
        return source[:byte_pos].count(b"\n")


def chunk_file(
    file_path: str,
    config: ChunkingConfig | None = None,
) -> list[CodeChunk]:
    """Convenience function to chunk a file.

    Args:
        file_path: Path to the file to chunk.
        config: Optional chunking configuration.

    Returns:
        List of CodeChunk objects.
    """
    chunker = ASTChunker(config)
    return chunker.chunk_file(file_path)


def get_chunk_for_lines(
    file_path: str,
    start_line: int,
    end_line: int,
    config: ChunkingConfig | None = None,
) -> CodeChunk | None:
    """Get the semantic chunk containing specific lines.

    This is useful for getting context around a specific location
    while maintaining semantic boundaries.

    Args:
        file_path: Path to the file.
        start_line: Start line of the region of interest.
        end_line: End line of the region of interest.
        config: Optional chunking configuration.

    Returns:
        The CodeChunk containing the specified lines, or None.
    """
    chunks = chunk_file(file_path, config)

    for chunk in chunks:
        if chunk.start_line <= start_line and chunk.end_line >= end_line:
            return chunk

    # If no exact match, find the best overlapping chunk
    best_chunk = None
    best_overlap = 0

    for chunk in chunks:
        overlap_start = max(chunk.start_line, start_line)
        overlap_end = min(chunk.end_line, end_line)
        overlap = max(0, overlap_end - overlap_start + 1)

        if overlap > best_overlap:
            best_overlap = overlap
            best_chunk = chunk

    return best_chunk
