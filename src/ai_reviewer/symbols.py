"""Symbol extraction and representation for repository mapping.

This module provides data structures and extraction logic for representing
code symbols (functions, classes, methods, fields) with their signatures
and metadata.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from tree_sitter import Node

from .cst_parser import CSTParser, Language

if TYPE_CHECKING:
    pass


class SymbolType(Enum):
    """Types of symbols that can be extracted from code."""

    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    INTERFACE = "interface"
    STRUCT = "struct"
    FIELD = "field"
    VARIABLE = "variable"
    CONSTANT = "constant"
    IMPORT = "import"
    MODULE = "module"


class Visibility(Enum):
    """Symbol visibility/access modifiers."""

    PUBLIC = "public"
    PRIVATE = "private"
    PROTECTED = "protected"
    INTERNAL = "internal"


@dataclass
class Symbol:
    """Base class for all code symbols."""

    name: str
    symbol_type: SymbolType
    file_path: str
    start_line: int
    end_line: int
    signature: str = ""
    visibility: Visibility = Visibility.PUBLIC
    docstring: str | None = None

    @property
    def qualified_name(self) -> str:
        """Get the fully qualified name including file path."""
        return f"{self.file_path}:{self.name}"


@dataclass
class FieldSymbol(Symbol):
    """Represents a class field or struct member."""

    type_annotation: str | None = None
    default_value: str | None = None
    is_static: bool = False

    def __post_init__(self) -> None:
        self.symbol_type = SymbolType.FIELD


@dataclass
class ParameterInfo:
    """Information about a function/method parameter."""

    name: str
    type_annotation: str | None = None
    default_value: str | None = None
    is_variadic: bool = False
    is_keyword: bool = False


@dataclass
class FunctionSymbol(Symbol):
    """Represents a function or method."""

    parameters: list[ParameterInfo] = field(default_factory=list)
    return_type: str | None = None
    is_async: bool = False
    is_static: bool = False
    is_abstract: bool = False
    decorators: list[str] = field(default_factory=list)
    parent_class: str | None = None

    def __post_init__(self) -> None:
        if self.parent_class:
            self.symbol_type = SymbolType.METHOD
        else:
            self.symbol_type = SymbolType.FUNCTION


@dataclass
class ClassSymbol(Symbol):
    """Represents a class, interface, or struct."""

    bases: list[str] = field(default_factory=list)
    interfaces: list[str] = field(default_factory=list)
    methods: list[FunctionSymbol] = field(default_factory=list)
    fields: list[FieldSymbol] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)
    is_abstract: bool = False
    type_parameters: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.symbol_type not in (SymbolType.CLASS, SymbolType.INTERFACE, SymbolType.STRUCT):
            self.symbol_type = SymbolType.CLASS


@dataclass
class ImportInfo:
    """Information about an import statement."""

    module_path: str
    imported_names: list[str] = field(default_factory=list)
    alias: str | None = None
    is_wildcard: bool = False
    start_line: int = 0
    end_line: int = 0


@dataclass
class FileSymbols:
    """All symbols extracted from a single file."""

    file_path: str
    language: Language
    imports: list[ImportInfo] = field(default_factory=list)
    classes: list[ClassSymbol] = field(default_factory=list)
    functions: list[FunctionSymbol] = field(default_factory=list)
    variables: list[Symbol] = field(default_factory=list)

    @property
    def all_symbols(self) -> list[Symbol]:
        """Get all symbols in the file."""
        result: list[Symbol] = []
        result.extend(self.functions)
        for cls in self.classes:
            result.append(cls)
            result.extend(cls.methods)
            result.extend(cls.fields)
        result.extend(self.variables)
        return result


class SymbolExtractor:
    """Extracts symbols from source code using CST parsing."""

    def __init__(self, language: Language) -> None:
        """Initialize the extractor for a specific language."""
        self.language = language
        self.parser = CSTParser(language)

    def extract_from_source(self, source_code: str | bytes, file_path: str = "") -> FileSymbols:
        """Extract all symbols from source code.

        Args:
            source_code: The source code to analyze.
            file_path: Path to the source file (for symbol metadata).

        Returns:
            FileSymbols containing all extracted symbols.
        """
        if isinstance(source_code, str):
            source_bytes = source_code.encode("utf-8")
        else:
            source_bytes = source_code

        tree = self.parser.parse(source_bytes)
        return self._extract_from_tree(tree.root_node, source_bytes, file_path)

    def extract_from_file(self, file_path: str) -> FileSymbols:
        """Extract all symbols from a file.

        Args:
            file_path: Path to the file to analyze.

        Returns:
            FileSymbols containing all extracted symbols.
        """
        with open(file_path, "rb") as f:
            source_bytes = f.read()
        return self.extract_from_source(source_bytes, file_path)

    def _extract_from_tree(
        self, root: Node, source: bytes, file_path: str
    ) -> FileSymbols:
        """Extract symbols from a parsed tree."""
        file_symbols = FileSymbols(file_path=file_path, language=self.language)

        # Extract imports
        file_symbols.imports = self._extract_imports(root, source)

        # Extract top-level functions
        file_symbols.functions = self._extract_top_level_functions(root, source, file_path)

        # Extract classes with their methods and fields
        file_symbols.classes = self._extract_classes(root, source, file_path)

        # Extract global variables
        file_symbols.variables = self._extract_global_variables(root, source, file_path)

        return file_symbols

    def _extract_imports(self, root: Node, source: bytes) -> list[ImportInfo]:
        """Extract import statements from the tree."""
        imports: list[ImportInfo] = []

        if self.language == Language.PYTHON:
            imports.extend(self._extract_python_imports(root, source))
        elif self.language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX):
            imports.extend(self._extract_js_imports(root, source))
        elif self.language == Language.GO:
            imports.extend(self._extract_go_imports(root, source))
        elif self.language == Language.JAVA:
            imports.extend(self._extract_java_imports(root, source))
        elif self.language == Language.RUST:
            imports.extend(self._extract_rust_imports(root, source))

        return imports

    def _extract_python_imports(self, root: Node, source: bytes) -> list[ImportInfo]:
        """Extract Python import statements."""
        imports: list[ImportInfo] = []

        for node in CSTParser.walk_tree(root):
            if node.type == "import_statement":
                # import module [as alias]
                for child in node.children:
                    if child.type == "dotted_name":
                        module_path = self._get_text(child, source)
                        alias = None
                        # Check for alias
                        next_sib = child.next_sibling
                        if next_sib and next_sib.type == "as":
                            alias_node = next_sib.next_sibling
                            if alias_node:
                                alias = self._get_text(alias_node, source)
                        imports.append(ImportInfo(
                            module_path=module_path,
                            alias=alias,
                            start_line=node.start_point[0],
                            end_line=node.end_point[0],
                        ))
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name")
                        alias_node = child.child_by_field_name("alias")
                        if name_node:
                            imports.append(ImportInfo(
                                module_path=self._get_text(name_node, source),
                                alias=self._get_text(alias_node, source) if alias_node else None,
                                start_line=node.start_point[0],
                                end_line=node.end_point[0],
                            ))

            elif node.type == "import_from_statement":
                # from module import name [as alias]
                module_node = node.child_by_field_name("module_name")
                module_path = self._get_text(module_node, source) if module_node else ""

                imported_names: list[str] = []
                is_wildcard = False

                for child in node.children:
                    if child.type == "dotted_name" and child != module_node:
                        imported_names.append(self._get_text(child, source))
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name")
                        if name_node:
                            imported_names.append(self._get_text(name_node, source))
                    elif child.type == "wildcard_import":
                        is_wildcard = True

                imports.append(ImportInfo(
                    module_path=module_path,
                    imported_names=imported_names,
                    is_wildcard=is_wildcard,
                    start_line=node.start_point[0],
                    end_line=node.end_point[0],
                ))

        return imports

    def _extract_js_imports(self, root: Node, source: bytes) -> list[ImportInfo]:
        """Extract JavaScript/TypeScript import statements."""
        imports: list[ImportInfo] = []

        for node in CSTParser.walk_tree(root):
            if node.type == "import_statement":
                source_node = node.child_by_field_name("source")
                if source_node:
                    # Remove quotes from string
                    module_path = self._get_text(source_node, source).strip("'\"")

                    imported_names: list[str] = []
                    is_wildcard = False

                    for child in node.children:
                        if child.type == "import_clause":
                            for clause_child in CSTParser.walk_tree(child):
                                if clause_child.type == "identifier":
                                    imported_names.append(self._get_text(clause_child, source))
                                elif clause_child.type == "namespace_import":
                                    is_wildcard = True

                    imports.append(ImportInfo(
                        module_path=module_path,
                        imported_names=imported_names,
                        is_wildcard=is_wildcard,
                        start_line=node.start_point[0],
                        end_line=node.end_point[0],
                    ))

        return imports

    def _extract_go_imports(self, root: Node, source: bytes) -> list[ImportInfo]:
        """Extract Go import statements."""
        imports: list[ImportInfo] = []

        for node in CSTParser.walk_tree(root):
            if node.type == "import_declaration":
                for child in CSTParser.walk_tree(node):
                    if child.type == "import_spec":
                        path_node = child.child_by_field_name("path")
                        name_node = child.child_by_field_name("name")
                        if path_node:
                            module_path = self._get_text(path_node, source).strip('"')
                            alias = self._get_text(name_node, source) if name_node else None
                            imports.append(ImportInfo(
                                module_path=module_path,
                                alias=alias,
                                start_line=child.start_point[0],
                                end_line=child.end_point[0],
                            ))

        return imports

    def _extract_java_imports(self, root: Node, source: bytes) -> list[ImportInfo]:
        """Extract Java import statements."""
        imports: list[ImportInfo] = []

        for node in CSTParser.walk_tree(root):
            if node.type == "import_declaration":
                is_wildcard = False
                for child in node.children:
                    if child.type == "asterisk":
                        is_wildcard = True

                # Get the scoped identifier
                for child in node.children:
                    if child.type == "scoped_identifier":
                        module_path = self._get_text(child, source)
                        imports.append(ImportInfo(
                            module_path=module_path,
                            is_wildcard=is_wildcard,
                            start_line=node.start_point[0],
                            end_line=node.end_point[0],
                        ))
                        break

        return imports

    def _extract_rust_imports(self, root: Node, source: bytes) -> list[ImportInfo]:
        """Extract Rust use statements."""
        imports: list[ImportInfo] = []

        for node in CSTParser.walk_tree(root):
            if node.type == "use_declaration":
                # Get the use clause
                for child in node.children:
                    use_types = ("use_as_clause", "use_list", "scoped_identifier", "identifier")
                    if child.type in use_types:
                        module_path = self._get_text(child, source)
                        imports.append(ImportInfo(
                            module_path=module_path,
                            start_line=node.start_point[0],
                            end_line=node.end_point[0],
                        ))
                        break

        return imports

    def _extract_top_level_functions(
        self, root: Node, source: bytes, file_path: str
    ) -> list[FunctionSymbol]:
        """Extract top-level function definitions."""
        functions: list[FunctionSymbol] = []

        for node in root.children:
            if self._is_function_node(node):
                func = self._extract_function(node, source, file_path)
                if func:
                    functions.append(func)
            # Handle decorated functions (Python)
            elif node.type == "decorated_definition":
                for child in node.children:
                    if self._is_function_node(child):
                        func = self._extract_function(child, source, file_path)
                        if func:
                            functions.append(func)
                        break

        return functions

    def _is_function_node(self, node: Node) -> bool:
        """Check if a node is a function definition."""
        func_types = {
            Language.PYTHON: {"function_definition"},
            Language.JAVASCRIPT: {"function_declaration"},
            Language.TYPESCRIPT: {"function_declaration"},
            Language.TSX: {"function_declaration"},
            Language.GO: {"function_declaration"},
            Language.JAVA: {"method_declaration"},
            Language.RUST: {"function_item"},
        }
        return node.type in func_types.get(self.language, set())

    def _is_class_node(self, node: Node) -> bool:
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
        return node.type in class_types.get(self.language, set())

    def _extract_function(
        self, node: Node, source: bytes, file_path: str, parent_class: str | None = None
    ) -> FunctionSymbol | None:
        """Extract a function symbol from a node."""
        if self.language == Language.PYTHON:
            return self._extract_python_function(node, source, file_path, parent_class)
        elif self.language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX):
            return self._extract_js_function(node, source, file_path, parent_class)
        elif self.language == Language.GO:
            return self._extract_go_function(node, source, file_path, parent_class)
        elif self.language == Language.JAVA:
            return self._extract_java_function(node, source, file_path, parent_class)
        elif self.language == Language.RUST:
            return self._extract_rust_function(node, source, file_path, parent_class)
        return None

    def _extract_python_function(
        self, node: Node, source: bytes, file_path: str, parent_class: str | None = None
    ) -> FunctionSymbol | None:
        """Extract a Python function definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Check visibility (private if starts with _)
        visibility = Visibility.PRIVATE if name.startswith("_") else Visibility.PUBLIC

        # Extract parameters
        params_node = node.child_by_field_name("parameters")
        parameters = self._extract_python_parameters(params_node, source) if params_node else []

        # Extract return type
        return_type_node = node.child_by_field_name("return_type")
        return_type = self._get_text(return_type_node, source) if return_type_node else None

        # Extract decorators
        decorators: list[str] = []
        prev = node.prev_sibling
        while prev and prev.type == "decorator":
            decorators.insert(0, self._get_text(prev, source))
            prev = prev.prev_sibling

        # Build signature
        signature = self._build_python_signature(name, parameters, return_type, decorators)

        # Check for async
        is_async = any(child.type == "async" for child in node.children)

        return FunctionSymbol(
            name=name,
            symbol_type=SymbolType.METHOD if parent_class else SymbolType.FUNCTION,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            visibility=visibility,
            parameters=parameters,
            return_type=return_type,
            is_async=is_async,
            decorators=decorators,
            parent_class=parent_class,
        )

    def _extract_python_parameters(
        self, params_node: Node, source: bytes
    ) -> list[ParameterInfo]:
        """Extract parameters from Python function parameters node."""
        parameters: list[ParameterInfo] = []

        for child in params_node.children:
            if child.type == "identifier":
                parameters.append(ParameterInfo(name=self._get_text(child, source)))
            elif child.type == "typed_parameter":
                name_node = child.child_by_field_name("name")
                if not name_node and child.children:
                    name_node = child.children[0]
                type_node = child.child_by_field_name("type")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        type_annotation=self._get_text(type_node, source) if type_node else None,
                    ))
            elif child.type == "default_parameter":
                name_node = child.child_by_field_name("name")
                value_node = child.child_by_field_name("value")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        default_value=self._get_text(value_node, source) if value_node else None,
                    ))
            elif child.type == "typed_default_parameter":
                name_node = child.child_by_field_name("name")
                type_node = child.child_by_field_name("type")
                value_node = child.child_by_field_name("value")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        type_annotation=self._get_text(type_node, source) if type_node else None,
                        default_value=self._get_text(value_node, source) if value_node else None,
                    ))
            elif child.type == "list_splat_pattern":
                for subchild in child.children:
                    if subchild.type == "identifier":
                        parameters.append(ParameterInfo(
                            name=self._get_text(subchild, source),
                            is_variadic=True,
                        ))
            elif child.type == "dictionary_splat_pattern":
                for subchild in child.children:
                    if subchild.type == "identifier":
                        parameters.append(ParameterInfo(
                            name=self._get_text(subchild, source),
                            is_keyword=True,
                        ))

        return parameters

    def _build_python_signature(
        self,
        name: str,
        parameters: list[ParameterInfo],
        return_type: str | None,
        decorators: list[str],
    ) -> str:
        """Build a Python function signature string."""
        parts: list[str] = []

        # Add decorators
        for dec in decorators:
            parts.append(dec)

        # Build parameter string
        param_strs: list[str] = []
        for p in parameters:
            s = p.name
            if p.is_variadic:
                s = f"*{s}"
            elif p.is_keyword:
                s = f"**{s}"
            if p.type_annotation:
                s = f"{s}: {p.type_annotation}"
            if p.default_value:
                s = f"{s} = {p.default_value}"
            param_strs.append(s)

        sig = f"def {name}({', '.join(param_strs)})"
        if return_type:
            sig = f"{sig} -> {return_type}"
        sig = f"{sig}: ..."

        parts.append(sig)
        return "\n".join(parts)

    def _extract_js_function(
        self, node: Node, source: bytes, file_path: str, parent_class: str | None = None
    ) -> FunctionSymbol | None:
        """Extract a JavaScript/TypeScript function definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Extract parameters
        params_node = node.child_by_field_name("parameters")
        parameters = self._extract_js_parameters(params_node, source) if params_node else []

        # Extract return type (TypeScript)
        return_type = None
        for child in node.children:
            if child.type == "type_annotation":
                return_type = self._get_text(child, source).lstrip(": ")
                break

        # Check for async
        is_async = any(child.type == "async" for child in node.children)

        # Build signature
        param_strs = [p.name + (f": {p.type_annotation}" if p.type_annotation else "")
                      for p in parameters]
        signature = f"function {name}({', '.join(param_strs)})"
        if return_type:
            signature = f"{signature}: {return_type}"

        return FunctionSymbol(
            name=name,
            symbol_type=SymbolType.METHOD if parent_class else SymbolType.FUNCTION,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            parameters=parameters,
            return_type=return_type,
            is_async=is_async,
            parent_class=parent_class,
        )

    def _extract_js_parameters(self, params_node: Node, source: bytes) -> list[ParameterInfo]:
        """Extract parameters from JavaScript/TypeScript function."""
        parameters: list[ParameterInfo] = []

        for child in params_node.children:
            if child.type == "identifier":
                parameters.append(ParameterInfo(name=self._get_text(child, source)))
            elif child.type == "required_parameter" or child.type == "optional_parameter":
                name_node = child.child_by_field_name("pattern")
                type_node = child.child_by_field_name("type")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        type_annotation=self._get_text(type_node, source) if type_node else None,
                    ))
            elif child.type == "rest_parameter":
                for subchild in child.children:
                    if subchild.type == "identifier":
                        parameters.append(ParameterInfo(
                            name=self._get_text(subchild, source),
                            is_variadic=True,
                        ))

        return parameters

    def _extract_go_function(
        self, node: Node, source: bytes, file_path: str, parent_class: str | None = None
    ) -> FunctionSymbol | None:
        """Extract a Go function definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source).strip()
        if not name:
            return None

        # Check visibility (exported if starts with uppercase)
        visibility = Visibility.PUBLIC if name[0].isupper() else Visibility.PRIVATE

        # Extract parameters
        params_node = node.child_by_field_name("parameters")
        parameters = self._extract_go_parameters(params_node, source) if params_node else []

        # Extract return type
        result_node = node.child_by_field_name("result")
        return_type = self._get_text(result_node, source) if result_node else None

        # Check for receiver (method)
        receiver_node = node.child_by_field_name("receiver")
        receiver_type = None
        if receiver_node:
            for child in CSTParser.walk_tree(receiver_node):
                if child.type == "type_identifier":
                    receiver_type = self._get_text(child, source)
                    parent_class = receiver_type
                    break

        # Build signature
        param_strs = [f"{p.name} {p.type_annotation}" if p.type_annotation else p.name
                      for p in parameters]
        if receiver_type:
            signature = f"func ({receiver_type}) {name}({', '.join(param_strs)})"
        else:
            signature = f"func {name}({', '.join(param_strs)})"
        if return_type:
            signature = f"{signature} {return_type}"

        return FunctionSymbol(
            name=name,
            symbol_type=SymbolType.METHOD if parent_class else SymbolType.FUNCTION,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            visibility=visibility,
            parameters=parameters,
            return_type=return_type,
            parent_class=parent_class,
        )

    def _extract_go_parameters(self, params_node: Node, source: bytes) -> list[ParameterInfo]:
        """Extract parameters from Go function."""
        parameters: list[ParameterInfo] = []

        for child in params_node.children:
            if child.type == "parameter_declaration":
                names: list[str] = []
                type_str: str | None = None
                for subchild in child.children:
                    if subchild.type == "identifier":
                        names.append(self._get_text(subchild, source))
                    elif subchild.type in (
                        "type_identifier", "pointer_type", "slice_type", "array_type"
                    ):
                        type_str = self._get_text(subchild, source)
                for name in names:
                    parameters.append(ParameterInfo(name=name, type_annotation=type_str))

        return parameters

    def _extract_java_function(
        self, node: Node, source: bytes, file_path: str, parent_class: str | None = None
    ) -> FunctionSymbol | None:
        """Extract a Java method definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Extract modifiers
        modifiers: list[str] = []
        visibility = Visibility.PUBLIC
        is_static = False
        is_abstract = False

        for child in node.children:
            if child.type == "modifiers":
                mod_text = self._get_text(child, source)
                modifiers = mod_text.split()
                if "private" in modifiers:
                    visibility = Visibility.PRIVATE
                elif "protected" in modifiers:
                    visibility = Visibility.PROTECTED
                is_static = "static" in modifiers
                is_abstract = "abstract" in modifiers

        # Extract return type
        type_node = node.child_by_field_name("type")
        return_type = self._get_text(type_node, source) if type_node else None

        # Extract parameters
        params_node = node.child_by_field_name("parameters")
        parameters = self._extract_java_parameters(params_node, source) if params_node else []

        # Build signature
        mod_str = " ".join(modifiers) + " " if modifiers else ""
        param_strs = [f"{p.type_annotation} {p.name}" for p in parameters if p.type_annotation]
        signature = f"{mod_str}{return_type or 'void'} {name}({', '.join(param_strs)})"

        return FunctionSymbol(
            name=name,
            symbol_type=SymbolType.METHOD,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            visibility=visibility,
            parameters=parameters,
            return_type=return_type,
            is_static=is_static,
            is_abstract=is_abstract,
            parent_class=parent_class,
        )

    def _extract_java_parameters(self, params_node: Node, source: bytes) -> list[ParameterInfo]:
        """Extract parameters from Java method."""
        parameters: list[ParameterInfo] = []

        for child in params_node.children:
            if child.type == "formal_parameter":
                type_node = child.child_by_field_name("type")
                name_node = child.child_by_field_name("name")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        type_annotation=self._get_text(type_node, source) if type_node else None,
                    ))
            elif child.type == "spread_parameter":
                type_node = child.child_by_field_name("type")
                name_node = child.child_by_field_name("name")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        type_annotation=self._get_text(type_node, source) if type_node else None,
                        is_variadic=True,
                    ))

        return parameters

    def _extract_rust_function(
        self, node: Node, source: bytes, file_path: str, parent_class: str | None = None
    ) -> FunctionSymbol | None:
        """Extract a Rust function definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Check visibility (pub keyword)
        visibility = Visibility.PRIVATE
        for child in node.children:
            if child.type == "visibility_modifier":
                visibility = Visibility.PUBLIC
                break

        # Extract parameters
        params_node = node.child_by_field_name("parameters")
        parameters = self._extract_rust_parameters(params_node, source) if params_node else []

        # Extract return type
        return_type_node = node.child_by_field_name("return_type")
        return_type = None
        if return_type_node:
            for child in return_type_node.children:
                if child.is_named:
                    return_type = self._get_text(child, source)
                    break

        # Check for async
        is_async = any(child.type == "async" for child in node.children)

        # Build signature
        vis_str = "pub " if visibility == Visibility.PUBLIC else ""
        async_str = "async " if is_async else ""
        param_strs = [f"{p.name}: {p.type_annotation}" if p.type_annotation else p.name
                      for p in parameters]
        signature = f"{vis_str}{async_str}fn {name}({', '.join(param_strs)})"
        if return_type:
            signature = f"{signature} -> {return_type}"

        return FunctionSymbol(
            name=name,
            symbol_type=SymbolType.METHOD if parent_class else SymbolType.FUNCTION,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            visibility=visibility,
            parameters=parameters,
            return_type=return_type,
            is_async=is_async,
            parent_class=parent_class,
        )

    def _extract_rust_parameters(self, params_node: Node, source: bytes) -> list[ParameterInfo]:
        """Extract parameters from Rust function."""
        parameters: list[ParameterInfo] = []

        for child in params_node.children:
            if child.type == "parameter":
                name_node = child.child_by_field_name("pattern")
                type_node = child.child_by_field_name("type")
                if name_node:
                    parameters.append(ParameterInfo(
                        name=self._get_text(name_node, source),
                        type_annotation=self._get_text(type_node, source) if type_node else None,
                    ))
            elif child.type == "self_parameter":
                parameters.append(ParameterInfo(name="self"))

        return parameters

    def _extract_classes(
        self, root: Node, source: bytes, file_path: str
    ) -> list[ClassSymbol]:
        """Extract class definitions from the tree."""
        classes: list[ClassSymbol] = []

        for node in root.children:
            if self._is_class_node(node):
                cls = self._extract_class(node, source, file_path)
                if cls:
                    classes.append(cls)

        return classes

    def _extract_class(
        self, node: Node, source: bytes, file_path: str
    ) -> ClassSymbol | None:
        """Extract a class symbol from a node."""
        if self.language == Language.PYTHON:
            return self._extract_python_class(node, source, file_path)
        elif self.language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX):
            return self._extract_js_class(node, source, file_path)
        elif self.language == Language.GO:
            return self._extract_go_struct(node, source, file_path)
        elif self.language == Language.JAVA:
            return self._extract_java_class(node, source, file_path)
        elif self.language == Language.RUST:
            return self._extract_rust_struct(node, source, file_path)
        return None

    def _extract_python_class(
        self, node: Node, source: bytes, file_path: str
    ) -> ClassSymbol | None:
        """Extract a Python class definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Check visibility
        visibility = Visibility.PRIVATE if name.startswith("_") else Visibility.PUBLIC

        # Extract base classes
        bases: list[str] = []
        superclass_node = node.child_by_field_name("superclasses")
        if superclass_node:
            for child in superclass_node.children:
                if child.type == "identifier" or child.type == "attribute":
                    bases.append(self._get_text(child, source))

        # Extract decorators
        decorators: list[str] = []
        prev = node.prev_sibling
        while prev and prev.type == "decorator":
            decorators.insert(0, self._get_text(prev, source))
            prev = prev.prev_sibling

        # Extract body (methods and fields)
        methods: list[FunctionSymbol] = []
        fields: list[FieldSymbol] = []

        body_node = node.child_by_field_name("body")
        if body_node:
            for child in body_node.children:
                if child.type == "function_definition":
                    method = self._extract_python_function(child, source, file_path, name)
                    if method:
                        methods.append(method)
                elif child.type == "expression_statement":
                    # Check for annotated assignment (class variable)
                    for subchild in child.children:
                        if subchild.type == "assignment":
                            left = subchild.child_by_field_name("left")
                            right = subchild.child_by_field_name("right")
                            if left and left.type == "identifier":
                                fields.append(FieldSymbol(
                                    name=self._get_text(left, source),
                                    symbol_type=SymbolType.FIELD,
                                    file_path=file_path,
                                    start_line=subchild.start_point[0],
                                    end_line=subchild.end_point[0],
                                    default_value=self._get_text(right, source) if right else None,
                                ))

        # Build signature
        sig_parts = decorators.copy()
        base_str = f"({', '.join(bases)})" if bases else ""
        sig_parts.append(f"class {name}{base_str}:")
        signature = "\n".join(sig_parts)

        return ClassSymbol(
            name=name,
            symbol_type=SymbolType.CLASS,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            visibility=visibility,
            bases=bases,
            methods=methods,
            fields=fields,
            decorators=decorators,
        )

    def _extract_js_class(
        self, node: Node, source: bytes, file_path: str
    ) -> ClassSymbol | None:
        """Extract a JavaScript/TypeScript class definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Extract base class
        bases: list[str] = []
        for child in node.children:
            if child.type == "class_heritage":
                for heritage_child in child.children:
                    if heritage_child.type == "extends_clause":
                        for ext_child in heritage_child.children:
                            if ext_child.type == "identifier":
                                bases.append(self._get_text(ext_child, source))

        # Extract interfaces (TypeScript)
        interfaces: list[str] = []
        for child in node.children:
            if child.type == "class_heritage":
                for heritage_child in child.children:
                    if heritage_child.type == "implements_clause":
                        for impl_child in heritage_child.children:
                            if impl_child.type == "type_identifier":
                                interfaces.append(self._get_text(impl_child, source))

        # Extract methods and fields
        methods: list[FunctionSymbol] = []
        fields: list[FieldSymbol] = []

        body_node = node.child_by_field_name("body")
        if body_node:
            for child in body_node.children:
                if child.type in ("method_definition", "public_field_definition"):
                    if child.type == "method_definition":
                        method = self._extract_js_method(child, source, file_path, name)
                        if method:
                            methods.append(method)
                    else:
                        field = self._extract_js_field(child, source, file_path)
                        if field:
                            fields.append(field)

        # Build signature
        base_str = f" extends {bases[0]}" if bases else ""
        impl_str = f" implements {', '.join(interfaces)}" if interfaces else ""
        signature = f"class {name}{base_str}{impl_str}"

        return ClassSymbol(
            name=name,
            symbol_type=SymbolType.CLASS,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            bases=bases,
            interfaces=interfaces,
            methods=methods,
            fields=fields,
        )

    def _extract_js_method(
        self, node: Node, source: bytes, file_path: str, parent_class: str
    ) -> FunctionSymbol | None:
        """Extract a JavaScript/TypeScript class method."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Extract parameters
        params_node = node.child_by_field_name("parameters")
        parameters = self._extract_js_parameters(params_node, source) if params_node else []

        # Extract return type (TypeScript)
        return_type = None
        for child in node.children:
            if child.type == "type_annotation":
                return_type = self._get_text(child, source).lstrip(": ")

        # Build signature
        param_strs = [p.name + (f": {p.type_annotation}" if p.type_annotation else "")
                      for p in parameters]
        signature = f"{name}({', '.join(param_strs)})"
        if return_type:
            signature = f"{signature}: {return_type}"

        return FunctionSymbol(
            name=name,
            symbol_type=SymbolType.METHOD,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            parameters=parameters,
            return_type=return_type,
            parent_class=parent_class,
        )

    def _extract_js_field(
        self, node: Node, source: bytes, file_path: str
    ) -> FieldSymbol | None:
        """Extract a JavaScript/TypeScript class field."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Extract type annotation
        type_annotation = None
        for child in node.children:
            if child.type == "type_annotation":
                type_annotation = self._get_text(child, source).lstrip(": ")

        return FieldSymbol(
            name=name,
            symbol_type=SymbolType.FIELD,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            type_annotation=type_annotation,
        )

    def _extract_go_struct(
        self, node: Node, source: bytes, file_path: str
    ) -> ClassSymbol | None:
        """Extract a Go struct definition."""
        # Find the type spec within type declaration
        for child in node.children:
            if child.type == "type_spec":
                name_node = child.child_by_field_name("name")
                type_node = child.child_by_field_name("type")

                if not name_node or not type_node:
                    continue
                if type_node.type != "struct_type":
                    continue

                name = self._get_text(name_node, source).strip()
                if not name:
                    continue

                visibility = Visibility.PUBLIC if name[0].isupper() else Visibility.PRIVATE

                # Extract fields
                fields: list[FieldSymbol] = []
                for struct_child in type_node.children:
                    if struct_child.type == "field_declaration_list":
                        for field_node in struct_child.children:
                            if field_node.type == "field_declaration":
                                field = self._extract_go_field(field_node, source, file_path)
                                if field:
                                    fields.append(field)

                signature = f"type {name} struct"

                return ClassSymbol(
                    name=name,
                    symbol_type=SymbolType.STRUCT,
                    file_path=file_path,
                    start_line=node.start_point[0],
                    end_line=node.end_point[0],
                    signature=signature,
                    visibility=visibility,
                    fields=fields,
                )

        return None

    def _extract_go_field(
        self, node: Node, source: bytes, file_path: str
    ) -> FieldSymbol | None:
        """Extract a Go struct field."""
        names: list[str] = []
        type_str: str | None = None

        for child in node.children:
            if child.type == "field_identifier":
                names.append(self._get_text(child, source))
            elif child.type in ("type_identifier", "pointer_type", "slice_type", "array_type"):
                type_str = self._get_text(child, source)

        if names:
            name = names[0]
            visibility = Visibility.PUBLIC if name[0].isupper() else Visibility.PRIVATE

            return FieldSymbol(
                name=name,
                symbol_type=SymbolType.FIELD,
                file_path=file_path,
                start_line=node.start_point[0],
                end_line=node.end_point[0],
                type_annotation=type_str,
                visibility=visibility,
            )

        return None

    def _extract_java_class(
        self, node: Node, source: bytes, file_path: str
    ) -> ClassSymbol | None:
        """Extract a Java class definition."""
        name_node = node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)

        # Check if interface
        is_interface = node.type == "interface_declaration"
        symbol_type = SymbolType.INTERFACE if is_interface else SymbolType.CLASS

        # Extract modifiers
        visibility = Visibility.PUBLIC
        is_abstract = False
        for child in node.children:
            if child.type == "modifiers":
                mod_text = self._get_text(child, source)
                if "private" in mod_text:
                    visibility = Visibility.PRIVATE
                elif "protected" in mod_text:
                    visibility = Visibility.PROTECTED
                is_abstract = "abstract" in mod_text

        # Extract superclass
        bases: list[str] = []
        superclass_node = node.child_by_field_name("superclass")
        if superclass_node:
            for child in superclass_node.children:
                if child.type == "type_identifier":
                    bases.append(self._get_text(child, source))

        # Extract interfaces
        interfaces: list[str] = []
        interfaces_node = node.child_by_field_name("interfaces")
        if interfaces_node:
            for child in CSTParser.walk_tree(interfaces_node):
                if child.type == "type_identifier":
                    interfaces.append(self._get_text(child, source))

        # Extract methods and fields
        methods: list[FunctionSymbol] = []
        fields: list[FieldSymbol] = []

        body_node = node.child_by_field_name("body")
        if body_node:
            for child in body_node.children:
                if child.type in ("method_declaration", "constructor_declaration"):
                    method = self._extract_java_function(child, source, file_path, name)
                    if method:
                        methods.append(method)
                elif child.type == "field_declaration":
                    field = self._extract_java_field(child, source, file_path)
                    if field:
                        fields.append(field)

        # Build signature
        keyword = "interface" if is_interface else "class"
        base_str = f" extends {bases[0]}" if bases else ""
        impl_str = f" implements {', '.join(interfaces)}" if interfaces else ""
        signature = f"{keyword} {name}{base_str}{impl_str}"

        return ClassSymbol(
            name=name,
            symbol_type=symbol_type,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            signature=signature,
            visibility=visibility,
            bases=bases,
            interfaces=interfaces,
            methods=methods,
            fields=fields,
            is_abstract=is_abstract,
        )

    def _extract_java_field(
        self, node: Node, source: bytes, file_path: str
    ) -> FieldSymbol | None:
        """Extract a Java class field."""
        type_node = node.child_by_field_name("type")
        declarator_node = node.child_by_field_name("declarator")

        if not declarator_node:
            return None

        name_node = declarator_node.child_by_field_name("name")
        if not name_node:
            return None

        name = self._get_text(name_node, source)
        type_annotation = self._get_text(type_node, source) if type_node else None

        # Extract modifiers
        visibility = Visibility.PUBLIC
        is_static = False
        for child in node.children:
            if child.type == "modifiers":
                mod_text = self._get_text(child, source)
                if "private" in mod_text:
                    visibility = Visibility.PRIVATE
                elif "protected" in mod_text:
                    visibility = Visibility.PROTECTED
                is_static = "static" in mod_text

        return FieldSymbol(
            name=name,
            symbol_type=SymbolType.FIELD,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            type_annotation=type_annotation,
            visibility=visibility,
            is_static=is_static,
        )

    def _extract_rust_struct(
        self, node: Node, source: bytes, file_path: str
    ) -> ClassSymbol | None:
        """Extract a Rust struct or impl definition."""
        if node.type == "struct_item":
            name_node = node.child_by_field_name("name")
            if not name_node:
                return None

            name = self._get_text(name_node, source)

            # Check visibility
            visibility = Visibility.PRIVATE
            for child in node.children:
                if child.type == "visibility_modifier":
                    visibility = Visibility.PUBLIC
                    break

            # Extract fields
            fields: list[FieldSymbol] = []
            body_node = node.child_by_field_name("body")
            if body_node:
                for child in body_node.children:
                    if child.type == "field_declaration":
                        field = self._extract_rust_field(child, source, file_path)
                        if field:
                            fields.append(field)

            vis_str = "pub " if visibility == Visibility.PUBLIC else ""
            signature = f"{vis_str}struct {name}"

            return ClassSymbol(
                name=name,
                symbol_type=SymbolType.STRUCT,
                file_path=file_path,
                start_line=node.start_point[0],
                end_line=node.end_point[0],
                signature=signature,
                visibility=visibility,
                fields=fields,
            )

        elif node.type == "impl_item":
            # Extract impl block methods
            type_node = node.child_by_field_name("type")
            if not type_node:
                return None

            name = self._get_text(type_node, source)

            # Extract methods
            methods: list[FunctionSymbol] = []
            body_node = node.child_by_field_name("body")
            if body_node:
                for child in body_node.children:
                    if child.type == "function_item":
                        method = self._extract_rust_function(child, source, file_path, name)
                        if method:
                            methods.append(method)

            signature = f"impl {name}"

            return ClassSymbol(
                name=name,
                symbol_type=SymbolType.STRUCT,
                file_path=file_path,
                start_line=node.start_point[0],
                end_line=node.end_point[0],
                signature=signature,
                methods=methods,
            )

        return None

    def _extract_rust_field(
        self, node: Node, source: bytes, file_path: str
    ) -> FieldSymbol | None:
        """Extract a Rust struct field."""
        name_node = node.child_by_field_name("name")
        type_node = node.child_by_field_name("type")

        if not name_node:
            return None

        name = self._get_text(name_node, source)
        type_annotation = self._get_text(type_node, source) if type_node else None

        # Check visibility
        visibility = Visibility.PRIVATE
        for child in node.children:
            if child.type == "visibility_modifier":
                visibility = Visibility.PUBLIC
                break

        return FieldSymbol(
            name=name,
            symbol_type=SymbolType.FIELD,
            file_path=file_path,
            start_line=node.start_point[0],
            end_line=node.end_point[0],
            type_annotation=type_annotation,
            visibility=visibility,
        )

    def _extract_global_variables(
        self, root: Node, source: bytes, file_path: str
    ) -> list[Symbol]:
        """Extract global/module-level variable declarations."""
        variables: list[Symbol] = []

        if self.language == Language.PYTHON:
            for node in root.children:
                if node.type == "expression_statement":
                    for child in node.children:
                        if child.type == "assignment":
                            left = child.child_by_field_name("left")
                            if left and left.type == "identifier":
                                name = self._get_text(left, source)
                                variables.append(Symbol(
                                    name=name,
                                    symbol_type=SymbolType.VARIABLE,
                                    file_path=file_path,
                                    start_line=node.start_point[0],
                                    end_line=node.end_point[0],
                                    visibility=(
                                        Visibility.PRIVATE if name.startswith("_")
                                        else Visibility.PUBLIC
                                    ),
                                ))

        elif self.language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX):
            for node in root.children:
                if node.type in ("variable_declaration", "lexical_declaration"):
                    for child in node.children:
                        if child.type == "variable_declarator":
                            name_node = child.child_by_field_name("name")
                            if name_node:
                                variables.append(Symbol(
                                    name=self._get_text(name_node, source),
                                    symbol_type=SymbolType.VARIABLE,
                                    file_path=file_path,
                                    start_line=node.start_point[0],
                                    end_line=node.end_point[0],
                                ))

        return variables

    @staticmethod
    def _get_text(node: Node, source: bytes) -> str:
        """Get the text content of a node."""
        return source[node.start_byte:node.end_byte].decode("utf-8")
