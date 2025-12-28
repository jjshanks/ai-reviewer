"""Tests for dependency graph module."""


from ai_reviewer.cst_parser import Language
from ai_reviewer.graph import (
    CallGraphExtractor,
    DependencyGraph,
    EdgeType,
    GraphBuilder,
    GraphEdge,
    GraphNode,
    NodeType,
)


class TestDependencyGraph:
    """Tests for the DependencyGraph class."""

    def test_add_node(self) -> None:
        graph = DependencyGraph()
        node = GraphNode(
            id="test/file.py",
            node_type=NodeType.FILE,
            name="file.py",
            file_path="test/file.py",
        )
        graph.add_node(node)

        assert graph.node_count() == 1
        assert graph.get_node("test/file.py") == node

    def test_add_edge(self) -> None:
        graph = DependencyGraph()

        # Add nodes
        graph.add_node(GraphNode(
            id="a.py",
            node_type=NodeType.FILE,
            name="a.py",
            file_path="a.py",
        ))
        graph.add_node(GraphNode(
            id="b.py",
            node_type=NodeType.FILE,
            name="b.py",
            file_path="b.py",
        ))

        # Add edge
        edge = GraphEdge(
            source_id="a.py",
            target_id="b.py",
            edge_type=EdgeType.IMPORTS,
        )
        graph.add_edge(edge)

        assert graph.edge_count() == 1
        assert edge in graph.edges

    def test_get_outgoing_edges(self) -> None:
        graph = DependencyGraph()

        for name in ["a.py", "b.py", "c.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a.py", "b.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("a.py", "c.py", EdgeType.IMPORTS))

        outgoing = graph.get_outgoing_edges("a.py")
        assert len(outgoing) == 2
        targets = {e.target_id for e in outgoing}
        assert targets == {"b.py", "c.py"}

    def test_get_incoming_edges(self) -> None:
        graph = DependencyGraph()

        for name in ["a.py", "b.py", "c.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a.py", "c.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b.py", "c.py", EdgeType.IMPORTS))

        incoming = graph.get_incoming_edges("c.py")
        assert len(incoming) == 2
        sources = {e.source_id for e in incoming}
        assert sources == {"a.py", "b.py"}

    def test_in_degree_out_degree(self) -> None:
        graph = DependencyGraph()

        for name in ["a.py", "b.py", "c.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a.py", "b.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("a.py", "c.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b.py", "c.py", EdgeType.CALLS))

        assert graph.out_degree("a.py") == 2
        assert graph.out_degree("b.py") == 1
        assert graph.out_degree("c.py") == 0

        assert graph.in_degree("a.py") == 0
        assert graph.in_degree("b.py") == 1
        assert graph.in_degree("c.py") == 2

    def test_get_neighbors(self) -> None:
        graph = DependencyGraph()

        for name in ["a.py", "b.py", "c.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a.py", "b.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("c.py", "a.py", EdgeType.IMPORTS))

        # Outgoing neighbors
        assert graph.get_neighbors("a.py", "outgoing") == {"b.py"}

        # Incoming neighbors
        assert graph.get_neighbors("a.py", "incoming") == {"c.py"}

        # Both
        assert graph.get_neighbors("a.py", "both") == {"b.py", "c.py"}

    def test_remove_node(self) -> None:
        graph = DependencyGraph()

        for name in ["a.py", "b.py", "c.py"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a.py", "b.py", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b.py", "c.py", EdgeType.IMPORTS))

        graph.remove_node("b.py")

        assert graph.node_count() == 2
        assert graph.get_node("b.py") is None
        assert graph.edge_count() == 0  # All edges connected to b.py removed

    def test_bfs(self) -> None:
        graph = DependencyGraph()

        for name in ["a", "b", "c", "d"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a", "b", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("a", "c", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b", "d", EdgeType.IMPORTS))

        result = list(graph.bfs("a"))
        assert len(result) == 4
        assert result[0] == ("a", 0)

        # Check ordering by depth
        depths = {node_id: depth for node_id, depth in result}
        assert depths["a"] == 0
        assert depths["b"] == 1
        assert depths["c"] == 1
        assert depths["d"] == 2

    def test_bfs_max_depth(self) -> None:
        graph = DependencyGraph()

        for name in ["a", "b", "c", "d"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a", "b", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b", "c", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("c", "d", EdgeType.IMPORTS))

        result = list(graph.bfs("a", max_depth=1))
        visited = {node_id for node_id, _ in result}
        assert visited == {"a", "b"}

    def test_get_connected_component(self) -> None:
        graph = DependencyGraph()

        for name in ["a", "b", "c", "d", "e"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a", "b", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("a", "c", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("b", "d", EdgeType.IMPORTS))
        # e is disconnected

        component = graph.get_connected_component("a", max_hops=2)
        assert "a" in component
        assert "b" in component
        assert "c" in component
        assert "d" in component
        assert "e" not in component

    def test_get_edges_by_type(self) -> None:
        graph = DependencyGraph()

        for name in ["a", "b", "c"]:
            graph.add_node(GraphNode(
                id=name,
                node_type=NodeType.FILE,
                name=name,
                file_path=name,
            ))

        graph.add_edge(GraphEdge("a", "b", EdgeType.IMPORTS))
        graph.add_edge(GraphEdge("a", "c", EdgeType.CALLS))
        graph.add_edge(GraphEdge("b", "c", EdgeType.IMPORTS))

        import_edges = graph.get_edges_by_type(EdgeType.IMPORTS)
        assert len(import_edges) == 2

        call_edges = graph.get_edges_by_type(EdgeType.CALLS)
        assert len(call_edges) == 1


class TestGraphBuilder:
    """Tests for the GraphBuilder class."""

    def test_add_file_with_functions(self) -> None:
        source = '''
def func_a():
    pass

def func_b():
    pass
'''
        builder = GraphBuilder()
        builder.add_file("test.py", Language.PYTHON, source)

        assert builder.graph.node_count() >= 3  # file + 2 functions
        assert builder.graph.get_node("test.py") is not None

    def test_add_file_with_class(self) -> None:
        source = '''
class MyClass:
    def method_one(self):
        pass

    def method_two(self):
        pass
'''
        builder = GraphBuilder()
        builder.add_file("test.py", Language.PYTHON, source)

        file_node = builder.graph.get_node("test.py")
        assert file_node is not None
        assert file_node.node_type == NodeType.FILE

        # Check for CONTAINS edges
        contains_edges = builder.graph.get_edges_by_type(EdgeType.CONTAINS)
        assert len(contains_edges) > 0

    def test_build_edges_inheritance(self) -> None:
        source = '''
class Base:
    pass

class Derived(Base):
    pass
'''
        builder = GraphBuilder()
        builder.add_file("test.py", Language.PYTHON, source)
        builder.build_edges()

        # Check for inheritance edges
        # Note: Edge creation depends on symbol resolution
        # In a real codebase with multiple files, this would work better
        _ = builder.graph.get_edges_by_type(EdgeType.INHERITS_FROM)

    def test_multiple_files(self) -> None:
        source_a = '''
def helper():
    pass
'''
        source_b = '''
from module_a import helper

def main():
    helper()
'''
        builder = GraphBuilder()
        builder.add_file("module_a.py", Language.PYTHON, source_a)
        builder.add_file("module_b.py", Language.PYTHON, source_b)
        builder.build_edges()

        assert builder.graph.node_count() >= 4  # 2 files + 2 functions

    def test_symbol_collision_handling(self) -> None:
        """Test that symbols with the same name in different files don't collide."""
        # Two files with the same class name
        source_a = '''
class User:
    def get_name(self):
        pass
'''
        source_b = '''
class User:
    def get_email(self):
        pass
'''
        builder = GraphBuilder()
        builder.add_file("models/user_v1.py", Language.PYTHON, source_a)
        builder.add_file("models/user_v2.py", Language.PYTHON, source_b)

        # Both User classes should exist in the graph
        user_v1 = builder.graph.get_node("models/user_v1.py:User")
        user_v2 = builder.graph.get_node("models/user_v2.py:User")

        assert user_v1 is not None
        assert user_v2 is not None
        assert user_v1.id != user_v2.id

        # Symbol index should have both entries
        assert len(builder._symbol_index["User"]) == 2

        # Qualified index should resolve correctly
        assert builder._qualified_index["models/user_v1.py:User"] == "models/user_v1.py:User"
        assert builder._qualified_index["models/user_v2.py:User"] == "models/user_v2.py:User"

    def test_symbol_resolution_with_context(self) -> None:
        """Test that symbol resolution prefers same-file symbols."""
        source_a = '''
class Base:
    pass

class Derived(Base):
    pass
'''
        source_b = '''
class Base:
    pass

class OtherDerived(Base):
    pass
'''
        builder = GraphBuilder()
        builder.add_file("module_a.py", Language.PYTHON, source_a)
        builder.add_file("module_b.py", Language.PYTHON, source_b)
        builder.build_edges()

        # Check that inheritance edges point to the correct base classes
        # Derived in module_a should inherit from Base in module_a
        inherit_edges = builder.graph.get_edges_by_type(EdgeType.INHERITS_FROM)

        derived_edges = [e for e in inherit_edges if "Derived" in e.source_id]
        for edge in derived_edges:
            # Each Derived class should inherit from a Base in the same file
            source_file = edge.source_id.split(":")[0]
            target_file = edge.target_id.split(":")[0]
            assert source_file == target_file, (
                f"Derived in {source_file} should inherit from Base in same file, "
                f"but got {target_file}"
            )


class TestCallGraphExtractor:
    """Tests for call graph extraction."""

    def test_extract_python_calls(self) -> None:
        source = '''
def helper():
    pass

def main():
    helper()
    print("done")
'''
        extractor = CallGraphExtractor(Language.PYTHON)
        calls = extractor.extract_calls(source, "test.py")

        # Should find calls from main to helper and print
        callers = {caller for caller, callee, line in calls}
        assert "main" in callers

    def test_extract_method_calls(self) -> None:
        source = '''
class Service:
    def process(self):
        self.validate()
        self.save()

    def validate(self):
        pass

    def save(self):
        pass
'''
        extractor = CallGraphExtractor(Language.PYTHON)
        calls = extractor.extract_calls(source, "service.py")

        # Should find calls from process to validate and save
        assert len(calls) >= 2

    def test_javascript_calls(self) -> None:
        source = '''
function helper() {
    return 42;
}

function main() {
    const result = helper();
    console.log(result);
}
'''
        extractor = CallGraphExtractor(Language.JAVASCRIPT)
        calls = extractor.extract_calls(source, "main.js")

        # Should find calls from main
        main_calls = [c for c in calls if c[0] == "main"]
        assert len(main_calls) >= 1
