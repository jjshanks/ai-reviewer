"""Tests for the CST parser module."""

import pytest

from ai_reviewer.cst_parser import (
    CSTParser,
    Language,
    NodeInfo,
    create_parser,
    detect_language,
)


class TestLanguageDetection:
    """Tests for language detection from file paths."""

    @pytest.mark.parametrize(
        "file_path,expected",
        [
            ("example.py", Language.PYTHON),
            ("test.js", Language.JAVASCRIPT),
            ("app.mjs", Language.JAVASCRIPT),
            ("config.cjs", Language.JAVASCRIPT),
            ("component.ts", Language.TYPESCRIPT),
            ("component.tsx", Language.TSX),
            ("main.go", Language.GO),
            ("App.java", Language.JAVA),
            ("lib.rs", Language.RUST),
            ("unknown.xyz", None),
            ("no_extension", None),
        ],
    )
    def test_detect_language(self, file_path: str, expected: Language | None) -> None:
        """Test language detection from file extensions."""
        assert detect_language(file_path) == expected

    def test_create_parser_for_known_extension(self) -> None:
        """Test creating a parser for a known file extension."""
        parser = create_parser("example.py")
        assert parser is not None
        assert parser.language == Language.PYTHON

    def test_create_parser_for_unknown_extension(self) -> None:
        """Test creating a parser for an unknown file extension."""
        parser = create_parser("unknown.xyz")
        assert parser is None


class TestCSTParserPython:
    """Tests for parsing Python code."""

    @pytest.fixture
    def parser(self) -> CSTParser:
        """Create a Python parser."""
        return CSTParser(Language.PYTHON)

    def test_parse_simple_function(self, parser: CSTParser) -> None:
        """Test parsing a simple Python function."""
        code = """
def hello():
    print("Hello, World!")
"""
        tree = parser.parse(code)
        assert tree is not None
        assert tree.root_node.type == "module"

    def test_find_function_definitions(self, parser: CSTParser) -> None:
        """Test finding function definitions."""
        code = """
def foo():
    pass

def bar(x, y):
    return x + y

class Example:
    def method(self):
        pass
"""
        tree = parser.parse(code)
        functions = parser.get_function_definitions(tree.root_node, Language.PYTHON)
        assert len(functions) == 3

    def test_find_class_definitions(self, parser: CSTParser) -> None:
        """Test finding class definitions."""
        code = """
class Foo:
    pass

class Bar(Foo):
    def __init__(self):
        pass
"""
        tree = parser.parse(code)
        classes = parser.get_class_definitions(tree.root_node, Language.PYTHON)
        assert len(classes) == 2

    def test_walk_tree(self, parser: CSTParser) -> None:
        """Test walking the syntax tree."""
        code = "x = 1"
        tree = parser.parse(code)
        nodes = list(parser.walk_tree(tree.root_node))
        assert len(nodes) > 0
        # Should include module, expression_statement, assignment, etc.
        node_types = [n.type for n in nodes]
        assert "module" in node_types

    def test_find_named_nodes(self, parser: CSTParser) -> None:
        """Test finding named nodes."""
        code = "x = 1"
        tree = parser.parse(code)
        named_nodes = parser.find_named_nodes(tree.root_node)
        assert len(named_nodes) > 0
        # All returned nodes should be named
        assert all(n.is_named for n in named_nodes)

    def test_get_node_info(self, parser: CSTParser) -> None:
        """Test getting node information."""
        code = "x = 1"
        source_bytes = code.encode("utf-8")
        tree = parser.parse(source_bytes)

        info = parser.get_node_info(tree.root_node, source_bytes)
        assert isinstance(info, NodeInfo)
        assert info.type == "module"
        assert info.start_line == 0
        assert info.is_named is True

    def test_find_nodes_by_type(self, parser: CSTParser) -> None:
        """Test finding nodes by type."""
        code = """
x = 1
y = 2
z = 3
"""
        tree = parser.parse(code)
        identifiers = parser.find_nodes_by_type(tree.root_node, "identifier")
        assert len(identifiers) == 3

    def test_pretty_print_tree(self, parser: CSTParser) -> None:
        """Test pretty printing the tree."""
        code = "x = 1"
        source_bytes = code.encode("utf-8")
        tree = parser.parse(source_bytes)

        output = parser.pretty_print_tree(tree.root_node, source_bytes)
        assert "module" in output
        assert "x = 1" in output or "'x = 1'" in output


class TestCSTParserJavaScript:
    """Tests for parsing JavaScript code."""

    @pytest.fixture
    def parser(self) -> CSTParser:
        """Create a JavaScript parser."""
        return CSTParser(Language.JAVASCRIPT)

    def test_parse_function_declaration(self, parser: CSTParser) -> None:
        """Test parsing a JavaScript function declaration."""
        code = """
function hello() {
    console.log("Hello!");
}
"""
        tree = parser.parse(code)
        assert tree is not None
        functions = parser.get_function_definitions(tree.root_node, Language.JAVASCRIPT)
        assert len(functions) == 1

    def test_parse_arrow_function(self, parser: CSTParser) -> None:
        """Test parsing arrow functions."""
        code = """
const add = (a, b) => a + b;
const greet = name => `Hello, ${name}!`;
"""
        tree = parser.parse(code)
        functions = parser.get_function_definitions(tree.root_node, Language.JAVASCRIPT)
        assert len(functions) == 2

    def test_parse_class(self, parser: CSTParser) -> None:
        """Test parsing JavaScript classes."""
        code = """
class Person {
    constructor(name) {
        this.name = name;
    }

    greet() {
        return `Hello, ${this.name}!`;
    }
}
"""
        tree = parser.parse(code)
        classes = parser.get_class_definitions(tree.root_node, Language.JAVASCRIPT)
        assert len(classes) == 1


class TestCSTParserGo:
    """Tests for parsing Go code."""

    @pytest.fixture
    def parser(self) -> CSTParser:
        """Create a Go parser."""
        return CSTParser(Language.GO)

    def test_parse_function(self, parser: CSTParser) -> None:
        """Test parsing a Go function."""
        code = """
package main

func hello() {
    fmt.Println("Hello!")
}

func add(a, b int) int {
    return a + b
}
"""
        tree = parser.parse(code)
        functions = parser.get_function_definitions(tree.root_node, Language.GO)
        assert len(functions) == 2

    def test_parse_method(self, parser: CSTParser) -> None:
        """Test parsing a Go method."""
        code = """
package main

type Person struct {
    Name string
}

func (p Person) Greet() string {
    return "Hello, " + p.Name
}
"""
        tree = parser.parse(code)
        functions = parser.get_function_definitions(tree.root_node, Language.GO)
        # Should find the method declaration
        assert len(functions) == 1


class TestCSTParserRust:
    """Tests for parsing Rust code."""

    @pytest.fixture
    def parser(self) -> CSTParser:
        """Create a Rust parser."""
        return CSTParser(Language.RUST)

    def test_parse_function(self, parser: CSTParser) -> None:
        """Test parsing a Rust function."""
        code = """
fn hello() {
    println!("Hello!");
}

fn add(a: i32, b: i32) -> i32 {
    a + b
}
"""
        tree = parser.parse(code)
        functions = parser.get_function_definitions(tree.root_node, Language.RUST)
        assert len(functions) == 2

    def test_parse_struct_and_impl(self, parser: CSTParser) -> None:
        """Test parsing Rust struct and impl blocks."""
        code = """
struct Person {
    name: String,
}

impl Person {
    fn new(name: String) -> Self {
        Person { name }
    }

    fn greet(&self) -> String {
        format!("Hello, {}!", self.name)
    }
}
"""
        tree = parser.parse(code)
        classes = parser.get_class_definitions(tree.root_node, Language.RUST)
        # Should find struct_item and impl_item
        assert len(classes) == 2


class TestNodeInfo:
    """Tests for NodeInfo dataclass."""

    def test_node_info_from_node(self) -> None:
        """Test creating NodeInfo from a tree-sitter node."""
        parser = CSTParser(Language.PYTHON)
        code = "x = 42"
        source_bytes = code.encode("utf-8")
        tree = parser.parse(source_bytes)

        info = NodeInfo.from_node(tree.root_node, source_bytes)
        assert info.type == "module"
        assert info.text == "x = 42"
        assert info.start_line == 0
        assert info.end_line == 0
        assert info.is_named is True
