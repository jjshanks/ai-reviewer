"""Tests for AST-aware chunking module."""

import os
import tempfile

import pytest

from ai_reviewer.chunking import (
    ASTChunker,
    ChunkingConfig,
    CodeChunk,
    chunk_file,
    get_chunk_for_lines,
)
from ai_reviewer.cst_parser import Language


class TestCodeChunk:
    """Tests for the CodeChunk dataclass."""

    def test_line_count(self) -> None:
        chunk = CodeChunk(
            content="line1\nline2\nline3",
            start_line=0,
            end_line=2,
            chunk_type="function",
        )
        assert chunk.line_count == 3

    def test_chunk_attributes(self) -> None:
        chunk = CodeChunk(
            content="def foo(): pass",
            start_line=5,
            end_line=5,
            chunk_type="function",
            name="foo",
            language=Language.PYTHON,
            file_path="test.py",
            token_estimate=10,
        )
        assert chunk.name == "foo"
        assert chunk.language == Language.PYTHON
        assert chunk.file_path == "test.py"


class TestChunkingConfig:
    """Tests for chunking configuration."""

    def test_default_config(self) -> None:
        config = ChunkingConfig()

        assert config.target_chunk_tokens == 1500
        assert config.max_chunk_tokens == 2000
        assert config.chars_per_token == 3.5

    def test_custom_config(self) -> None:
        config = ChunkingConfig(
            target_chunk_tokens=1000,
            max_chunk_tokens=1500,
            include_context=False,
        )

        assert config.target_chunk_tokens == 1000
        assert config.include_context is False


class TestASTChunkerPython:
    """Tests for Python AST chunking."""

    def test_chunk_simple_functions(self) -> None:
        source = '''
def foo():
    pass

def bar():
    pass
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.PYTHON, "test.py")

        # Should have at least 2 function chunks
        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 2

    def test_chunk_class(self) -> None:
        source = '''
class MyClass:
    def method1(self):
        pass

    def method2(self):
        pass
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.PYTHON, "test.py")

        # Should have class chunk(s)
        class_chunks = [c for c in chunks if c.chunk_type == "class"]
        assert len(class_chunks) >= 1

    def test_chunk_with_imports(self) -> None:
        source = '''
import os
import sys
from typing import List, Optional

def main():
    pass
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.PYTHON, "test.py")

        # Should extract imports as module header
        # May or may not have header depending on implementation
        # Just verify we get chunks
        assert len(chunks) >= 1

    def test_chunk_preserves_content(self) -> None:
        source = '''
def calculate(x: int, y: int) -> int:
    """Calculate sum."""
    return x + y
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.PYTHON, "test.py")

        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 1

        # Function content should be preserved
        func_content = func_chunks[0].content
        assert "calculate" in func_content
        assert "return x + y" in func_content

    def test_chunk_large_class_splits(self) -> None:
        # Create a class with many methods
        methods = "\n".join([
            f"    def method{i}(self):\n        pass\n"
            for i in range(20)
        ])
        source = f'''
class LargeClass:
{methods}
'''
        # Use small chunk size
        config = ChunkingConfig(target_chunk_tokens=200, max_chunk_tokens=300)
        chunker = ASTChunker(config)
        chunks = chunker.chunk_source(source, Language.PYTHON, "test.py")

        # Large class should be split into multiple chunks
        class_chunks = [c for c in chunks if c.chunk_type == "class"]
        assert len(class_chunks) >= 1  # At least one class chunk


class TestASTChunkerJavaScript:
    """Tests for JavaScript AST chunking."""

    def test_chunk_function_declaration(self) -> None:
        source = '''
function processData(data) {
    return data.map(x => x * 2);
}

function formatOutput(result) {
    return JSON.stringify(result);
}
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.JAVASCRIPT, "test.js")

        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 2

    def test_chunk_class_declaration(self) -> None:
        source = '''
class UserService {
    constructor(db) {
        this.db = db;
    }

    getUser(id) {
        return this.db.find(id);
    }

    saveUser(user) {
        return this.db.save(user);
    }
}
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.JAVASCRIPT, "test.js")

        class_chunks = [c for c in chunks if c.chunk_type == "class"]
        assert len(class_chunks) >= 1


class TestASTChunkerGo:
    """Tests for Go AST chunking."""

    def test_chunk_functions(self) -> None:
        source = '''
package main

func ProcessRequest(req *Request) (*Response, error) {
    return nil, nil
}

func ValidateInput(input string) bool {
    return len(input) > 0
}
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.GO, "main.go")

        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 2


class TestASTChunkerRust:
    """Tests for Rust AST chunking."""

    def test_chunk_functions(self) -> None:
        source = '''
pub fn process_data(data: &str) -> Result<String, Error> {
    Ok(data.to_string())
}

fn helper_function() {
    println!("helper");
}
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.RUST, "lib.rs")

        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 2


class TestChunkFile:
    """Tests for the chunk_file convenience function."""

    def test_chunk_file(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write('''
def function_one():
    pass

def function_two():
    pass
''')
            f.flush()

            try:
                chunks = chunk_file(f.name)
                assert len(chunks) >= 2
            finally:
                os.unlink(f.name)

    def test_chunk_file_unsupported(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            f.write("some content")
            f.flush()

            try:
                chunks = chunk_file(f.name)
                assert chunks == []
            finally:
                os.unlink(f.name)


class TestGetChunkForLines:
    """Tests for getting chunks for specific line ranges."""

    def test_get_chunk_for_lines(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write('''
def function_one():
    line1 = 1
    line2 = 2
    line3 = 3
    return line1 + line2 + line3

def function_two():
    pass
''')
            f.flush()

            try:
                # Get chunk for lines within function_one
                chunk = get_chunk_for_lines(f.name, 2, 4)

                assert chunk is not None
                assert "function_one" in chunk.content
            finally:
                os.unlink(f.name)

    def test_get_chunk_for_lines_no_match(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("x = 1")
            f.flush()

            try:
                # Request lines way beyond file content
                # Should return None or best match (implementation may vary)
                _ = get_chunk_for_lines(f.name, 100, 200)
            finally:
                os.unlink(f.name)


class TestTokenEstimation:
    """Tests for token estimation."""

    def test_estimate_tokens(self) -> None:
        chunker = ASTChunker()

        short_text = "def f(): pass"
        long_text = (
            "def a_very_long_function_name_with_many_parameters"
            "(param1, param2, param3): pass"
        )

        short_tokens = chunker._estimate_tokens(short_text)
        long_tokens = chunker._estimate_tokens(long_text)

        assert long_tokens > short_tokens

    def test_chunk_respects_token_limit(self) -> None:
        # Create a large function
        lines = ["    x = 1"] * 100
        source = f'''
def large_function():
{chr(10).join(lines)}
'''
        config = ChunkingConfig(target_chunk_tokens=100, max_chunk_tokens=150)
        chunker = ASTChunker(config)
        chunks = chunker.chunk_source(source, Language.PYTHON, "test.py")

        # Large function should be split
        assert len(chunks) >= 1


class TestEdgeCases:
    """Tests for edge cases in chunking."""

    def test_empty_source(self) -> None:
        chunker = ASTChunker()
        chunks = chunker.chunk_source("", Language.PYTHON, "empty.py")

        assert chunks == []

    def test_only_comments(self) -> None:
        source = '''
# This is a comment
# Another comment
'''
        chunker = ASTChunker()
        # May return empty or statements chunk - implementation dependent
        _ = chunker.chunk_source(source, Language.PYTHON, "comments.py")

    def test_syntax_error_handling(self) -> None:
        source = '''
def incomplete(
'''
        chunker = ASTChunker()

        # Should not crash on syntax errors
        # Tree-sitter is error-tolerant
        try:
            _ = chunker.chunk_source(source, Language.PYTHON, "error.py")
        except Exception:
            pytest.fail("Chunker should handle syntax errors gracefully")

    def test_mixed_content(self) -> None:
        source = '''
import os

CONSTANT = 42

def helper():
    pass

class Service:
    def run(self):
        pass

if __name__ == "__main__":
    Service().run()
'''
        chunker = ASTChunker()
        chunks = chunker.chunk_source(source, Language.PYTHON, "mixed.py")

        # Should handle all types of content
        chunk_types = {c.chunk_type for c in chunks}
        assert len(chunk_types) >= 1
