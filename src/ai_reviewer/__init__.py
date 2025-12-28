"""AI Reviewer - Code analysis using tree-sitter for syntax parsing.

This package provides tools for:
- CST (Concrete Syntax Tree) parsing with tree-sitter
- Symbol extraction from source code
- Dependency graph construction
- PageRank-based code ranking
- Repository map generation for LLM context
- AST-aware code chunking
"""

# Core CST parsing
# AST-aware chunking
from ai_reviewer.chunking import (
    ASTChunker,
    ChunkingConfig,
    CodeChunk,
    chunk_file,
    get_chunk_for_lines,
)
from ai_reviewer.cst_parser import (
    CSTParser,
    Language,
    NodeInfo,
    create_parser,
    detect_language,
)

# Dependency graph
from ai_reviewer.graph import (
    CallGraphExtractor,
    DependencyGraph,
    EdgeType,
    GraphBuilder,
    GraphEdge,
    GraphNode,
    NodeType,
)

# Incremental parsing
from ai_reviewer.incremental import (
    DiffEntry,
    GitDiffParser,
    IncrementalParser,
    IncrementalRepoMap,
)

# Ranking
from ai_reviewer.ranking import (
    PageRankScorer,
    RankedNode,
    RankingConfig,
    TokenBudgetSelector,
)

# Repository mapping
from ai_reviewer.repo_map import (
    RepoMapConfig,
    RepositoryMap,
    generate_repo_map,
)

# Symbol extraction
from ai_reviewer.symbols import (
    ClassSymbol,
    FieldSymbol,
    FileSymbols,
    FunctionSymbol,
    ImportInfo,
    ParameterInfo,
    Symbol,
    SymbolExtractor,
    SymbolType,
    Visibility,
)

__all__ = [
    # Version
    "__version__",
    # CST parsing
    "CSTParser",
    "Language",
    "NodeInfo",
    "create_parser",
    "detect_language",
    # Symbol extraction
    "ClassSymbol",
    "FieldSymbol",
    "FileSymbols",
    "FunctionSymbol",
    "ImportInfo",
    "ParameterInfo",
    "Symbol",
    "SymbolExtractor",
    "SymbolType",
    "Visibility",
    # Dependency graph
    "CallGraphExtractor",
    "DependencyGraph",
    "EdgeType",
    "GraphBuilder",
    "GraphEdge",
    "GraphNode",
    "NodeType",
    # Ranking
    "PageRankScorer",
    "RankedNode",
    "RankingConfig",
    "TokenBudgetSelector",
    # Repository mapping
    "RepoMapConfig",
    "RepositoryMap",
    "generate_repo_map",
    # Incremental parsing
    "DiffEntry",
    "GitDiffParser",
    "IncrementalParser",
    "IncrementalRepoMap",
    # AST-aware chunking
    "ASTChunker",
    "ChunkingConfig",
    "CodeChunk",
    "chunk_file",
    "get_chunk_for_lines",
]

__version__ = "0.1.0"
