"""Incremental parsing and diff-based updates for repository mapping.

This module provides functionality for efficiently updating the repository
map when only a subset of files have changed, avoiding full re-parsing.
"""

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .cst_parser import Language, detect_language
from .repo_map import RepoMapConfig, RepositoryMap
from .symbols import FileSymbols, SymbolExtractor


@dataclass
class FileState:
    """Cached state of a parsed file."""

    file_path: str
    content_hash: str
    language: Language
    last_modified: float
    symbols_json: str  # Serialized FileSymbols


@dataclass
class DiffEntry:
    """A single entry in a git diff."""

    file_path: str
    status: str  # 'A' (added), 'M' (modified), 'D' (deleted), 'R' (renamed)
    old_path: str | None = None  # For renames


@dataclass
class IncrementalState:
    """State for incremental parsing."""

    file_states: dict[str, FileState] = field(default_factory=dict)
    last_commit: str | None = None


class GitDiffParser:
    """Parses git diff output to identify changed files."""

    def __init__(self, repo_path: str) -> None:
        """Initialize the diff parser.

        Args:
            repo_path: Path to the git repository.
        """
        self.repo_path = repo_path

    def get_changed_files(
        self,
        base_ref: str = "HEAD~1",
        head_ref: str = "HEAD",
    ) -> list[DiffEntry]:
        """Get list of files changed between two refs.

        Args:
            base_ref: Base git reference (default: HEAD~1).
            head_ref: Head git reference (default: HEAD).

        Returns:
            List of DiffEntry objects describing changes.
        """
        try:
            result = subprocess.run(
                ["git", "diff", "--name-status", base_ref, head_ref],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError:
            return []

        entries: list[DiffEntry] = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) < 2:
                continue

            status = parts[0][0]  # First character of status
            if status == "R":
                # Rename: R100\told_path\tnew_path
                old_path = parts[1] if len(parts) > 1 else None
                new_path = parts[2] if len(parts) > 2 else parts[1]
                entries.append(DiffEntry(
                    file_path=new_path,
                    status="R",
                    old_path=old_path,
                ))
            else:
                entries.append(DiffEntry(
                    file_path=parts[1],
                    status=status,
                ))

        return entries

    def get_current_commit(self) -> str | None:
        """Get the current commit hash.

        Returns:
            Current commit hash or None if not in a git repo.
        """
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            return None

    def get_staged_files(self) -> list[DiffEntry]:
        """Get list of staged files.

        Returns:
            List of DiffEntry objects for staged changes.
        """
        try:
            result = subprocess.run(
                ["git", "diff", "--name-status", "--cached"],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError:
            return []

        entries: list[DiffEntry] = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                entries.append(DiffEntry(
                    file_path=parts[1],
                    status=parts[0][0],
                ))

        return entries

    def get_merge_base(self, base_branch: str = "main") -> str | None:
        """Get the merge base commit between base_branch and HEAD.

        Args:
            base_branch: The base branch to compare against.

        Returns:
            The merge base commit hash or None if not found.
        """
        try:
            result = subprocess.run(
                ["git", "merge-base", base_branch, "HEAD"],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            return None

    def get_pr_files(self, base_branch: str = "main") -> list[DiffEntry]:
        """Get files changed in the current PR/branch vs base.

        Args:
            base_branch: The base branch to compare against.

        Returns:
            List of DiffEntry objects.
        """
        merge_base = self.get_merge_base(base_branch)
        if not merge_base:
            return []

        return self.get_changed_files(merge_base, "HEAD")


class IncrementalParser:
    """Parses files incrementally, caching results for unchanged files."""

    def __init__(
        self,
        repo_path: str,
        cache_path: str | None = None,
    ) -> None:
        """Initialize the incremental parser.

        Args:
            repo_path: Path to the repository root.
            cache_path: Optional path for the cache file.
        """
        self.repo_path = Path(repo_path)
        default_cache = self.repo_path / ".repo_map_cache.json"
        self.cache_path = Path(cache_path) if cache_path else default_cache
        self.state = self._load_state()

    def _load_state(self) -> IncrementalState:
        """Load cached state from disk."""
        if not self.cache_path.exists():
            return IncrementalState()

        try:
            with open(self.cache_path) as f:
                data = json.load(f)

            state = IncrementalState(last_commit=data.get("last_commit"))
            for path, file_data in data.get("files", {}).items():
                state.file_states[path] = FileState(
                    file_path=file_data["file_path"],
                    content_hash=file_data["content_hash"],
                    language=Language(file_data["language"]),
                    last_modified=file_data["last_modified"],
                    symbols_json=file_data["symbols_json"],
                )
            return state
        except (json.JSONDecodeError, KeyError, ValueError):
            return IncrementalState()

    def _save_state(self) -> None:
        """Save cached state to disk."""
        data = {
            "last_commit": self.state.last_commit,
            "files": {},
        }

        for path, file_state in self.state.file_states.items():
            data["files"][path] = {
                "file_path": file_state.file_path,
                "content_hash": file_state.content_hash,
                "language": file_state.language.value,
                "last_modified": file_state.last_modified,
                "symbols_json": file_state.symbols_json,
            }

        with open(self.cache_path, "w") as f:
            json.dump(data, f)

    def _compute_hash(self, content: bytes) -> str:
        """Compute hash of file content."""
        return hashlib.sha256(content).hexdigest()

    def _needs_reparse(self, file_path: str) -> bool:
        """Check if a file needs to be re-parsed."""
        abs_path = self.repo_path / file_path
        if not abs_path.exists():
            return False

        cached = self.state.file_states.get(file_path)
        if not cached:
            return True

        # Check modification time first (fast check)
        mtime = abs_path.stat().st_mtime
        if mtime != cached.last_modified:
            # Content might have changed, verify with hash
            with open(abs_path, "rb") as f:
                content_hash = self._compute_hash(f.read())
            if content_hash != cached.content_hash:
                return True

        return False

    def get_files_to_parse(
        self,
        diff_entries: list[DiffEntry] | None = None,
    ) -> list[str]:
        """Get list of files that need to be parsed.

        Args:
            diff_entries: Optional list of diff entries to check.

        Returns:
            List of file paths that need parsing.
        """
        to_parse: list[str] = []

        if diff_entries:
            # Only check files in the diff
            for entry in diff_entries:
                if entry.status == "D":
                    continue  # Skip deleted files
                if self._needs_reparse(entry.file_path):
                    to_parse.append(entry.file_path)
        else:
            # Check all known files
            for file_path in self.state.file_states:
                if self._needs_reparse(file_path):
                    to_parse.append(file_path)

        return to_parse

    def parse_file(self, file_path: str) -> FileSymbols | None:
        """Parse a file and update the cache.

        Args:
            file_path: Path to the file (relative to repo root).

        Returns:
            FileSymbols if successful, None otherwise.
        """
        abs_path = self.repo_path / file_path
        if not abs_path.exists():
            # File was deleted
            self.state.file_states.pop(file_path, None)
            return None

        language = detect_language(file_path)
        if not language:
            return None

        with open(abs_path, "rb") as f:
            content = f.read()

        extractor = SymbolExtractor(language)
        symbols = extractor.extract_from_source(content, file_path)

        # Update cache
        self.state.file_states[file_path] = FileState(
            file_path=file_path,
            content_hash=self._compute_hash(content),
            language=language,
            last_modified=abs_path.stat().st_mtime,
            symbols_json=self._serialize_symbols(symbols),
        )

        return symbols

    def get_cached_symbols(self, file_path: str) -> FileSymbols | None:
        """Get cached symbols for a file.

        Args:
            file_path: Path to the file.

        Returns:
            FileSymbols from cache if available, None otherwise.
        """
        cached = self.state.file_states.get(file_path)
        if cached:
            return self._deserialize_symbols(cached.symbols_json, cached.language)
        return None

    def _serialize_symbols(self, symbols: FileSymbols) -> str:
        """Serialize FileSymbols to JSON."""
        data = {
            "file_path": symbols.file_path,
            "language": symbols.language.value,
            "imports": [
                {
                    "module_path": imp.module_path,
                    "imported_names": imp.imported_names,
                    "alias": imp.alias,
                    "is_wildcard": imp.is_wildcard,
                    "start_line": imp.start_line,
                    "end_line": imp.end_line,
                }
                for imp in symbols.imports
            ],
            "functions": [
                {
                    "name": func.name,
                    "signature": func.signature,
                    "start_line": func.start_line,
                    "end_line": func.end_line,
                    "return_type": func.return_type,
                    "is_async": func.is_async,
                }
                for func in symbols.functions
            ],
            "classes": [
                {
                    "name": cls.name,
                    "signature": cls.signature,
                    "start_line": cls.start_line,
                    "end_line": cls.end_line,
                    "bases": cls.bases,
                    "interfaces": cls.interfaces,
                    "methods": [
                        {
                            "name": m.name,
                            "signature": m.signature,
                            "start_line": m.start_line,
                            "end_line": m.end_line,
                        }
                        for m in cls.methods
                    ],
                    "fields": [
                        {
                            "name": f.name,
                            "type_annotation": f.type_annotation,
                            "start_line": f.start_line,
                            "end_line": f.end_line,
                        }
                        for f in cls.fields
                    ],
                }
                for cls in symbols.classes
            ],
            "variables": [
                {
                    "name": var.name,
                    "symbol_type": var.symbol_type.value,
                    "signature": var.signature,
                    "start_line": var.start_line,
                    "end_line": var.end_line,
                }
                for var in symbols.variables
            ],
        }
        return json.dumps(data)

    def _deserialize_symbols(self, json_str: str, language: Language) -> FileSymbols:
        """Deserialize FileSymbols from JSON."""
        from .symbols import (
            ClassSymbol,
            FieldSymbol,
            FunctionSymbol,
            ImportInfo,
            Symbol,
            SymbolType,
        )

        data = json.loads(json_str)

        imports = [
            ImportInfo(
                module_path=imp["module_path"],
                imported_names=imp["imported_names"],
                alias=imp.get("alias"),
                is_wildcard=imp["is_wildcard"],
                start_line=imp["start_line"],
                end_line=imp["end_line"],
            )
            for imp in data.get("imports", [])
        ]

        functions = [
            FunctionSymbol(
                name=func["name"],
                symbol_type=SymbolType.FUNCTION,
                file_path=data["file_path"],
                signature=func["signature"],
                start_line=func["start_line"],
                end_line=func["end_line"],
                return_type=func.get("return_type"),
                is_async=func.get("is_async", False),
            )
            for func in data.get("functions", [])
        ]

        classes = []
        for cls_data in data.get("classes", []):
            methods = [
                FunctionSymbol(
                    name=m["name"],
                    symbol_type=SymbolType.METHOD,
                    file_path=data["file_path"],
                    signature=m["signature"],
                    start_line=m["start_line"],
                    end_line=m["end_line"],
                    parent_class=cls_data["name"],
                )
                for m in cls_data.get("methods", [])
            ]

            fields = [
                FieldSymbol(
                    name=f["name"],
                    symbol_type=SymbolType.FIELD,
                    file_path=data["file_path"],
                    start_line=f["start_line"],
                    end_line=f["end_line"],
                    type_annotation=f.get("type_annotation"),
                )
                for f in cls_data.get("fields", [])
            ]

            classes.append(ClassSymbol(
                name=cls_data["name"],
                symbol_type=SymbolType.CLASS,
                file_path=data["file_path"],
                signature=cls_data["signature"],
                start_line=cls_data["start_line"],
                end_line=cls_data["end_line"],
                bases=cls_data.get("bases", []),
                interfaces=cls_data.get("interfaces", []),
                methods=methods,
                fields=fields,
            ))

        variables = [
            Symbol(
                name=var["name"],
                symbol_type=SymbolType(var["symbol_type"]),
                file_path=data["file_path"],
                signature=var.get("signature", ""),
                start_line=var["start_line"],
                end_line=var["end_line"],
            )
            for var in data.get("variables", [])
        ]

        return FileSymbols(
            file_path=data["file_path"],
            language=language,
            imports=imports,
            functions=functions,
            classes=classes,
            variables=variables,
        )

    def save(self) -> None:
        """Save the current state to disk."""
        self._save_state()

    def clear_cache(self) -> None:
        """Clear all cached state."""
        self.state = IncrementalState()
        if self.cache_path.exists():
            self.cache_path.unlink()


class IncrementalRepoMap:
    """Repository map with incremental update support."""

    def __init__(
        self,
        repo_path: str,
        config: RepoMapConfig | None = None,
        cache_path: str | None = None,
    ) -> None:
        """Initialize the incremental repository map.

        Args:
            repo_path: Path to the repository root.
            config: Configuration for the repository map.
            cache_path: Optional path for the cache file.
        """
        self.repo_path = Path(repo_path)
        self.config = config or RepoMapConfig()
        self.parser = IncrementalParser(repo_path, cache_path)
        self.diff_parser = GitDiffParser(repo_path)
        self._repo_map: RepositoryMap | None = None

    def update(
        self,
        base_ref: str | None = None,
        head_ref: str = "HEAD",
        full_rebuild: bool = False,
    ) -> RepositoryMap:
        """Update the repository map.

        Args:
            base_ref: Base git reference for diff comparison.
            head_ref: Head git reference for diff comparison.
            full_rebuild: Force a full rebuild ignoring cache.

        Returns:
            Updated RepositoryMap.
        """
        if full_rebuild:
            self.parser.clear_cache()

        # Get changed files if we have a base ref
        diff_entries: list[DiffEntry] = []
        diff_files: list[str] = []

        if base_ref:
            diff_entries = self.diff_parser.get_changed_files(base_ref, head_ref)
            diff_files = [e.file_path for e in diff_entries if e.status != "D"]

        # Create new repository map
        self._repo_map = RepositoryMap(self.config)

        # Scan all files in the repository
        supported_extensions = {".py", ".js", ".ts", ".tsx", ".go", ".java", ".rs"}
        for file_path in self._scan_files():
            ext = os.path.splitext(file_path)[1].lower()
            if ext not in supported_extensions:
                continue

            # Check if file needs reparsing
            if diff_entries and file_path not in [e.file_path for e in diff_entries]:
                # File not in diff, try to use cache
                cached = self.parser.get_cached_symbols(file_path)
                if cached:
                    self._repo_map._graph_builder.add_file_symbols(cached)
                    continue

            # Parse the file
            symbols = self.parser.parse_file(file_path)
            if symbols:
                self._repo_map._graph_builder.add_file_symbols(symbols)

        # Build the map with diff boosting
        self._repo_map.build(diff_files=diff_files if diff_files else None)

        # Save cache
        self.parser.save()

        # Update last commit
        self.parser.state.last_commit = self.diff_parser.get_current_commit()

        return self._repo_map

    def update_for_pr(self, base_branch: str = "main") -> RepositoryMap:
        """Update the repository map for a PR review.

        Args:
            base_branch: The base branch to compare against.

        Returns:
            Updated RepositoryMap with PR changes boosted.
        """
        merge_base = self.diff_parser.get_merge_base(base_branch)
        if not merge_base:
            # Fall back to full rebuild if we can't find merge base
            return self.update(full_rebuild=True)

        return self.update(base_ref=merge_base, head_ref="HEAD")

    def _scan_files(self) -> Iterator[str]:
        """Scan repository for supported files."""
        for root, dirs, files in os.walk(self.repo_path):
            # Skip excluded directories
            dirs[:] = [
                d for d in dirs
                if not any(
                    Path(root) / d == self.repo_path / pattern.removeprefix("**/")
                        .removesuffix("/**")
                    for pattern in self.config.exclude_patterns
                    if "**" in pattern
                )
                and d not in {"node_modules", "__pycache__", ".git", "venv", "dist", "build"}
            ]

            for file in files:
                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, self.repo_path)
                yield rel_path

    def get_map(self) -> RepositoryMap | None:
        """Get the current repository map.

        Returns:
            The RepositoryMap if built, None otherwise.
        """
        return self._repo_map

    def to_xml(self) -> str:
        """Generate XML for the current map.

        Returns:
            XML string representation.
        """
        if not self._repo_map:
            self.update()
        return self._repo_map.to_xml() if self._repo_map else ""
