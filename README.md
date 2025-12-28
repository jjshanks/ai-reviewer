# AI Reviewer

AI-powered code reviewer using tree-sitter for syntax analysis.

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from ai_reviewer import CSTParser, Language

# Create a parser for Python
parser = CSTParser(Language.PYTHON)

# Parse some code
code = """
def hello():
    print("Hello, World!")
"""
tree = parser.parse(code)

# Find function definitions
functions = parser.get_function_definitions(tree.root_node, Language.PYTHON)
for func in functions:
    print(f"Found function: {func.text}")
```

## Supported Languages

- Python
- JavaScript
- TypeScript / TSX
- Go
- Java
- Rust

## Development

```bash
# Install with development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run linter
ruff check .

# Run type checker
mypy src/
```
