"""Tests for symbol extraction module."""


from ai_reviewer.cst_parser import Language
from ai_reviewer.symbols import (
    ClassSymbol,
    FieldSymbol,
    FileSymbols,
    FunctionSymbol,
    ParameterInfo,
    Symbol,
    SymbolExtractor,
    SymbolType,
    Visibility,
)


class TestSymbolDataStructures:
    """Tests for symbol data structures."""

    def test_symbol_qualified_name(self) -> None:
        symbol = Symbol(
            name="my_func",
            symbol_type=SymbolType.FUNCTION,
            file_path="src/module.py",
            start_line=10,
            end_line=20,
        )
        assert symbol.qualified_name == "src/module.py:my_func"

    def test_function_symbol_with_parameters(self) -> None:
        params = [
            ParameterInfo(name="x", type_annotation="int"),
            ParameterInfo(name="y", type_annotation="str", default_value="''"),
        ]
        func = FunctionSymbol(
            name="process",
            symbol_type=SymbolType.FUNCTION,
            file_path="test.py",
            start_line=1,
            end_line=10,
            parameters=params,
            return_type="bool",
        )
        assert func.name == "process"
        assert len(func.parameters) == 2
        assert func.return_type == "bool"

    def test_class_symbol_with_methods(self) -> None:
        method = FunctionSymbol(
            name="get_value",
            symbol_type=SymbolType.METHOD,
            file_path="test.py",
            start_line=5,
            end_line=7,
            parent_class="MyClass",
        )
        cls = ClassSymbol(
            name="MyClass",
            symbol_type=SymbolType.CLASS,
            file_path="test.py",
            start_line=1,
            end_line=10,
            bases=["BaseClass"],
            methods=[method],
        )
        assert cls.name == "MyClass"
        assert cls.bases == ["BaseClass"]
        assert len(cls.methods) == 1

    def test_field_symbol(self) -> None:
        field = FieldSymbol(
            name="count",
            symbol_type=SymbolType.FIELD,
            file_path="test.py",
            start_line=3,
            end_line=3,
            type_annotation="int",
            default_value="0",
        )
        assert field.name == "count"
        assert field.type_annotation == "int"
        assert field.symbol_type == SymbolType.FIELD

    def test_file_symbols_all_symbols(self) -> None:
        func = FunctionSymbol(
            name="helper",
            symbol_type=SymbolType.FUNCTION,
            file_path="test.py",
            start_line=1,
            end_line=5,
        )
        cls = ClassSymbol(
            name="Service",
            symbol_type=SymbolType.CLASS,
            file_path="test.py",
            start_line=10,
            end_line=30,
            methods=[
                FunctionSymbol(
                    name="run",
                    symbol_type=SymbolType.METHOD,
                    file_path="test.py",
                    start_line=12,
                    end_line=20,
                    parent_class="Service",
                )
            ],
        )
        file_symbols = FileSymbols(
            file_path="test.py",
            language=Language.PYTHON,
            functions=[func],
            classes=[cls],
        )
        all_syms = file_symbols.all_symbols
        assert len(all_syms) == 3  # func + class + method


class TestSymbolExtractorPython:
    """Tests for Python symbol extraction."""

    def test_extract_simple_function(self) -> None:
        source = '''
def greet(name: str) -> str:
    """Say hello."""
    return f"Hello, {name}!"
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "greet.py")

        assert len(symbols.functions) == 1
        func = symbols.functions[0]
        assert func.name == "greet"
        assert func.return_type == "str"
        assert len(func.parameters) == 1
        assert func.parameters[0].name == "name"
        assert func.parameters[0].type_annotation == "str"

    def test_extract_async_function(self) -> None:
        source = '''
async def fetch_data(url: str) -> dict:
    pass
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "async.py")

        assert len(symbols.functions) == 1
        func = symbols.functions[0]
        assert func.name == "fetch_data"
        assert func.is_async is True

    def test_extract_class_with_methods(self) -> None:
        source = '''
class Calculator:
    """A simple calculator."""

    def add(self, a: int, b: int) -> int:
        return a + b

    def multiply(self, a: int, b: int) -> int:
        return a * b
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "calc.py")

        assert len(symbols.classes) == 1
        cls = symbols.classes[0]
        assert cls.name == "Calculator"
        assert len(cls.methods) == 2
        assert {m.name for m in cls.methods} == {"add", "multiply"}

    def test_extract_class_with_inheritance(self) -> None:
        source = '''
class Animal:
    pass

class Dog(Animal):
    def bark(self) -> None:
        pass
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "animals.py")

        assert len(symbols.classes) == 2
        dog = next(c for c in symbols.classes if c.name == "Dog")
        assert dog.bases == ["Animal"]

    def test_extract_imports(self) -> None:
        source = '''
import os
import sys as system
from typing import Optional, List
from collections import defaultdict as dd
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "imports.py")

        assert len(symbols.imports) >= 3
        os_import = next((i for i in symbols.imports if i.module_path == "os"), None)
        assert os_import is not None

        typing_import = next((i for i in symbols.imports if i.module_path == "typing"), None)
        assert typing_import is not None
        assert "Optional" in typing_import.imported_names or "List" in typing_import.imported_names

    def test_extract_private_function(self) -> None:
        source = '''
def _private_helper() -> None:
    pass

def public_func() -> None:
    pass
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "funcs.py")

        private = next(f for f in symbols.functions if f.name == "_private_helper")
        public = next(f for f in symbols.functions if f.name == "public_func")

        assert private.visibility == Visibility.PRIVATE
        assert public.visibility == Visibility.PUBLIC

    def test_extract_decorated_function(self) -> None:
        source = '''
@staticmethod
def static_method():
    pass

@property
def my_property(self):
    return self._value
'''
        extractor = SymbolExtractor(Language.PYTHON)
        symbols = extractor.extract_from_source(source, "decorated.py")

        assert len(symbols.functions) == 2


class TestSymbolExtractorJavaScript:
    """Tests for JavaScript symbol extraction."""

    def test_extract_function_declaration(self) -> None:
        source = '''
function calculateTotal(items) {
    return items.reduce((sum, item) => sum + item.price, 0);
}
'''
        extractor = SymbolExtractor(Language.JAVASCRIPT)
        symbols = extractor.extract_from_source(source, "calc.js")

        assert len(symbols.functions) == 1
        func = symbols.functions[0]
        assert func.name == "calculateTotal"

    def test_extract_class(self) -> None:
        source = '''
class UserService {
    constructor(db) {
        this.db = db;
    }

    getUser(id) {
        return this.db.find(id);
    }
}
'''
        extractor = SymbolExtractor(Language.JAVASCRIPT)
        symbols = extractor.extract_from_source(source, "service.js")

        assert len(symbols.classes) == 1
        cls = symbols.classes[0]
        assert cls.name == "UserService"

    def test_extract_es6_imports(self) -> None:
        source = '''
import React from 'react';
import { useState, useEffect } from 'react';
'''
        extractor = SymbolExtractor(Language.JAVASCRIPT)
        symbols = extractor.extract_from_source(source, "component.js")

        assert len(symbols.imports) >= 1


class TestSymbolExtractorTypeScript:
    """Tests for TypeScript symbol extraction."""

    def test_extract_typed_function(self) -> None:
        source = '''
function processData(data: string[]): number {
    return data.length;
}
'''
        extractor = SymbolExtractor(Language.TYPESCRIPT)
        symbols = extractor.extract_from_source(source, "process.ts")

        assert len(symbols.functions) == 1
        func = symbols.functions[0]
        assert func.name == "processData"

    def test_extract_class_with_interface(self) -> None:
        source = '''
interface IService {
    execute(): void;
}

class MyService implements IService {
    execute(): void {
        console.log('executing');
    }
}
'''
        extractor = SymbolExtractor(Language.TYPESCRIPT)
        symbols = extractor.extract_from_source(source, "service.ts")

        assert len(symbols.classes) >= 1


class TestSymbolExtractorGo:
    """Tests for Go symbol extraction."""

    def test_extract_function(self) -> None:
        source = '''
package main

func ProcessRequest(req *http.Request) (*Response, error) {
    return nil, nil
}
'''
        extractor = SymbolExtractor(Language.GO)
        symbols = extractor.extract_from_source(source, "main.go")

        assert len(symbols.functions) == 1
        func = symbols.functions[0]
        assert func.name == "ProcessRequest"
        assert func.visibility == Visibility.PUBLIC  # Starts with uppercase

    def test_extract_struct(self) -> None:
        source = '''
package models

type User struct {
    ID    int
    Name  string
    Email string
}
'''
        extractor = SymbolExtractor(Language.GO)
        symbols = extractor.extract_from_source(source, "user.go")

        assert len(symbols.classes) == 1
        struct = symbols.classes[0]
        assert struct.name == "User"
        assert struct.symbol_type == SymbolType.STRUCT


class TestSymbolExtractorRust:
    """Tests for Rust symbol extraction."""

    def test_extract_function(self) -> None:
        source = '''
pub fn process_data(data: &str) -> Result<String, Error> {
    Ok(data.to_string())
}
'''
        extractor = SymbolExtractor(Language.RUST)
        symbols = extractor.extract_from_source(source, "lib.rs")

        assert len(symbols.functions) == 1
        func = symbols.functions[0]
        assert func.name == "process_data"
        assert func.visibility == Visibility.PUBLIC

    def test_extract_struct_with_impl(self) -> None:
        source = '''
pub struct Counter {
    value: i32,
}

impl Counter {
    pub fn new() -> Self {
        Counter { value: 0 }
    }

    pub fn increment(&mut self) {
        self.value += 1;
    }
}
'''
        extractor = SymbolExtractor(Language.RUST)
        symbols = extractor.extract_from_source(source, "counter.rs")

        # Should find both struct and impl
        assert len(symbols.classes) >= 1


class TestSymbolExtractorJava:
    """Tests for Java symbol extraction."""

    def test_extract_class_with_methods(self) -> None:
        source = '''
public class UserController {
    private UserService service;

    public User getUser(Long id) {
        return service.findById(id);
    }

    private void validateUser(User user) {
        // validation logic
    }
}
'''
        extractor = SymbolExtractor(Language.JAVA)
        symbols = extractor.extract_from_source(source, "UserController.java")

        assert len(symbols.classes) == 1
        cls = symbols.classes[0]
        assert cls.name == "UserController"
        assert len(cls.methods) == 2

        public_method = next(m for m in cls.methods if m.name == "getUser")
        assert public_method.visibility == Visibility.PUBLIC

        private_method = next(m for m in cls.methods if m.name == "validateUser")
        assert private_method.visibility == Visibility.PRIVATE
