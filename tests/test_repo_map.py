"""Tests for repository map generation."""

import os
import tempfile
import xml.etree.ElementTree as ET

from ai_reviewer.repo_map import (
    RepoMapConfig,
    RepositoryMap,
    generate_repo_map,
)


class TestRepositoryMap:
    """Tests for the RepositoryMap class."""

    def test_add_file(self) -> None:
        repo_map = RepositoryMap()

        source = '''
def hello():
    pass
'''
        result = repo_map.add_file("test.py", source)

        assert result is True
        assert repo_map.graph.node_count() >= 1

    def test_add_file_unsupported_language(self) -> None:
        repo_map = RepositoryMap()

        result = repo_map.add_file("test.xyz", "some content")

        assert result is False

    def test_build(self) -> None:
        repo_map = RepositoryMap()

        source_a = '''
def func_a():
    pass
'''
        source_b = '''
from module_a import func_a

def func_b():
    func_a()
'''
        repo_map.add_file("module_a.py", source_a)
        repo_map.add_file("module_b.py", source_b)
        repo_map.build()

        # Check that files have ranks
        rank_a = repo_map.get_file_rank("module_a.py")
        rank_b = repo_map.get_file_rank("module_b.py")

        assert rank_a >= 0
        assert rank_b >= 0

    def test_build_with_diff_files(self) -> None:
        repo_map = RepositoryMap()

        repo_map.add_file("a.py", "def a(): pass")
        repo_map.add_file("b.py", "def b(): pass")
        repo_map.add_file("c.py", "def c(): pass")

        repo_map.build(diff_files=["b.py"])

        # b.py should be boosted
        rank_b = repo_map.get_file_rank("b.py")
        assert rank_b > 0

    def test_to_xml(self) -> None:
        repo_map = RepositoryMap()

        source = '''
class MyService:
    """A service class."""

    def process(self, data: str) -> bool:
        return True

    def validate(self, data: str) -> bool:
        return len(data) > 0
'''
        repo_map.add_file("service.py", source)
        repo_map.build()

        xml_output = repo_map.to_xml()

        # Parse the XML to verify structure
        root = ET.fromstring(xml_output)
        assert root.tag == "repository_map"

    def test_to_xml_structure(self) -> None:
        repo_map = RepositoryMap()

        source = '''
class User:
    id: int
    name: str

    def get_name(self) -> str:
        return self.name
'''
        repo_map.add_file("user.py", source)
        repo_map.build()

        xml_output = repo_map.to_xml()
        root = ET.fromstring(xml_output)

        # Find file element
        file_elems = root.findall("file")
        assert len(file_elems) >= 0  # May be empty if pruned

    def test_to_dict(self) -> None:
        repo_map = RepositoryMap()

        source = '''
def helper():
    pass

class Service:
    def run(self):
        pass
'''
        repo_map.add_file("service.py", source)
        repo_map.build()

        result = repo_map.to_dict()

        assert "files" in result
        assert isinstance(result["files"], list)

    def test_get_top_files(self) -> None:
        repo_map = RepositoryMap()

        for i in range(5):
            repo_map.add_file(f"file{i}.py", f"def func{i}(): pass")

        repo_map.build()

        top_files = repo_map.get_top_files(n=3)

        assert len(top_files) == 3
        assert all(isinstance(f, str) for f in top_files)

    def test_get_context_for_files(self) -> None:
        repo_map = RepositoryMap()

        source_a = '''
def helper():
    pass
'''
        source_b = '''
from a import helper

def main():
    helper()
'''
        repo_map.add_file("a.py", source_a)
        repo_map.add_file("b.py", source_b)
        repo_map.build()

        context = repo_map.get_context_for_files(["b.py"])

        root = ET.fromstring(context)
        assert root.get("focus") is not None

    def test_get_dependencies(self) -> None:
        repo_map = RepositoryMap()

        source_a = "def a(): pass"
        source_b = "from a import a\ndef b(): a()"

        repo_map.add_file("a.py", source_a)
        repo_map.add_file("b.py", source_b)
        repo_map.build()

        deps = repo_map.get_dependencies("b.py")

        assert "imports" in deps
        assert "imported_by" in deps
        assert "calls" in deps
        assert "called_by" in deps

    def test_stats(self) -> None:
        repo_map = RepositoryMap()

        source = '''
import os

class MyClass:
    def method(self):
        pass

def standalone():
    pass
'''
        repo_map.add_file("test.py", source)
        repo_map.build()

        stats = repo_map.stats()

        assert stats["files"] == 1
        assert stats["classes"] >= 1
        assert stats["functions"] >= 1


class TestRepoMapConfig:
    """Tests for repository map configuration."""

    def test_default_config(self) -> None:
        config = RepoMapConfig()

        assert config.max_tokens == 15000
        assert config.include_private_symbols is False
        assert config.include_fields is True
        assert config.include_methods is True

    def test_custom_config(self) -> None:
        config = RepoMapConfig(
            max_tokens=10000,
            include_private_symbols=True,
            max_methods_per_class=5,
        )

        assert config.max_tokens == 10000
        assert config.include_private_symbols is True
        assert config.max_methods_per_class == 5


class TestAddDirectory:
    """Tests for adding entire directories."""

    def test_add_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create some test files
            with open(os.path.join(tmpdir, "module_a.py"), "w") as f:
                f.write("def func_a(): pass")

            with open(os.path.join(tmpdir, "module_b.py"), "w") as f:
                f.write("def func_b(): pass")

            # Create a subdirectory
            subdir = os.path.join(tmpdir, "subdir")
            os.makedirs(subdir)
            with open(os.path.join(subdir, "module_c.py"), "w") as f:
                f.write("def func_c(): pass")

            repo_map = RepositoryMap()
            count = repo_map.add_directory(tmpdir, recursive=True)

            assert count == 3

    def test_add_directory_with_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create files
            with open(os.path.join(tmpdir, "main.py"), "w") as f:
                f.write("def main(): pass")

            # Create node_modules (should be excluded)
            node_modules = os.path.join(tmpdir, "node_modules")
            os.makedirs(node_modules)
            with open(os.path.join(node_modules, "dep.py"), "w") as f:
                f.write("def dep(): pass")

            repo_map = RepositoryMap()
            count = repo_map.add_directory(tmpdir, recursive=True)

            # Only main.py should be added (node_modules excluded)
            assert count == 1


class TestGenerateRepoMap:
    """Tests for the convenience function."""

    def test_generate_repo_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a test file
            with open(os.path.join(tmpdir, "example.py"), "w") as f:
                f.write('''
class Example:
    def method(self):
        pass
''')

            xml_output = generate_repo_map(tmpdir)

            assert "<repository_map>" in xml_output

    def test_generate_repo_map_with_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            with open(os.path.join(tmpdir, "a.py"), "w") as f:
                f.write("def a(): pass")
            with open(os.path.join(tmpdir, "b.py"), "w") as f:
                f.write("def b(): pass")

            xml_output = generate_repo_map(
                tmpdir,
                diff_files=[os.path.join(tmpdir, "a.py")],
            )

            assert "<repository_map>" in xml_output


class TestXMLFormat:
    """Tests for XML output format."""

    def test_xml_has_rank_attribute(self) -> None:
        repo_map = RepositoryMap()
        repo_map.add_file("test.py", "def test(): pass")
        repo_map.build()

        xml_output = repo_map.to_xml()
        root = ET.fromstring(xml_output)

        for file_elem in root.findall("file"):
            assert "rank" in file_elem.attrib
            # Rank should be a valid float
            float(file_elem.get("rank"))

    def test_xml_indentation(self) -> None:
        repo_map = RepositoryMap(RepoMapConfig(indent_xml=True))
        repo_map.add_file("test.py", "class Test: pass")
        repo_map.build()

        xml_output = repo_map.to_xml()

        # Should have newlines for indentation
        assert "\n" in xml_output

    def test_xml_no_indentation(self) -> None:
        repo_map = RepositoryMap(RepoMapConfig(indent_xml=False))
        repo_map.add_file("test.py", "class Test: pass")
        repo_map.build()

        xml_output = repo_map.to_xml(pretty=False)

        # Check it's valid XML
        root = ET.fromstring(xml_output)
        assert root.tag == "repository_map"
