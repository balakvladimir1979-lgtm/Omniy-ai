"""Deterministic propositional-logic checker for explicit symbolic arguments.

This module does not extract facts from natural language or verify real-world evidence.
It only evaluates caller-supplied formulas and reports counterexamples.
"""
from __future__ import annotations

import re
from itertools import product
from typing import Any


class LogicSyntaxError(ValueError):
    """Raised when a propositional formula is malformed or exceeds safe limits."""


_TOKEN_RE = re.compile(
    r"\s*(?:(?P<iff><->|<=>)|(?P<implies>->|=>)|(?P<lparen>\()|(?P<rparen>\))|"
    r"(?P<and>&)|(?P<or>\|)|(?P<not>!|~)|(?P<word>[A-Za-z_][A-Za-z0-9_]*))"
)
_MAX_FORMULA_LENGTH = 2000
_MAX_TOTAL_FORMULA_LENGTH = 8000
_MAX_VARIABLES = 12
_MAX_RECURSIVE_OPERATORS = 100
_MAX_TOKENS = 400


def _tokenize(expression: str) -> list[tuple[str, str]]:
    if not isinstance(expression, str) or not expression.strip():
        raise LogicSyntaxError("Formula must be a non-empty string")
    if len(expression) > _MAX_FORMULA_LENGTH:
        raise LogicSyntaxError("Formula exceeds the maximum length")
    tokens: list[tuple[str, str]] = []
    position = 0
    recursive_operators = 0
    operator_count = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if not match:
            if expression[position:].strip() == "":
                break
            raise LogicSyntaxError(f"Unexpected token at position {position}")
        kind = match.lastgroup
        value = match.group(kind)
        if kind == "word":
            keyword = value.casefold()
            if keyword in {"and", "or", "not"}:
                kind = keyword
            elif keyword in {"true", "false"}:
                kind = keyword
            else:
                kind = "identifier"
        tokens.append((kind, value))
        if len(tokens) > _MAX_TOKENS:
            raise LogicSyntaxError("Formula exceeds the maximum token count")
        # The recursive-descent grammar recurses for unary negation, nested
        # parentheses, and right-associative implication. Bound their combined
        # count well below Python's recursion limit so hostile formulas fail
        # deterministically with LogicSyntaxError instead of RecursionError.
        if kind in {"not", "lparen", "implies"}:
            recursive_operators += 1
            if recursive_operators > _MAX_RECURSIVE_OPERATORS:
                raise LogicSyntaxError("Formula nesting exceeds the safe evaluation depth (maximum nesting depth)")
        if kind in {"not", "implies", "and", "or", "iff"}:
            operator_count += 1
            if operator_count > _MAX_RECURSIVE_OPERATORS:
                raise LogicSyntaxError("Formula complexity exceeds the safe evaluation depth (maximum operator count)")
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.index = 0

    def _peek(self) -> str | None:
        return self.tokens[self.index][0] if self.index < len(self.tokens) else None

    def _take(self, expected: str | None = None) -> tuple[str, str]:
        if self.index >= len(self.tokens):
            raise LogicSyntaxError("Unexpected end of formula")
        token = self.tokens[self.index]
        if expected is not None and token[0] != expected:
            raise LogicSyntaxError(f"Expected {expected}, got {token[1]}")
        self.index += 1
        return token

    def parse(self) -> Any:
        tree = self._parse_iff()
        if self._peek() is not None:
            raise LogicSyntaxError(f"Unexpected token {self.tokens[self.index][1]}")
        return tree

    def _parse_iff(self) -> Any:
        node = self._parse_implies()
        while self._peek() == "iff":
            self._take()
            node = ("iff", node, self._parse_implies())
        return node

    def _parse_implies(self) -> Any:
        left = self._parse_or()
        if self._peek() == "implies":
            self._take()
            return ("implies", left, self._parse_implies())
        return left

    def _parse_or(self) -> Any:
        node = self._parse_and()
        while self._peek() == "or":
            self._take()
            node = ("or", node, self._parse_and())
        return node

    def _parse_and(self) -> Any:
        node = self._parse_unary()
        while self._peek() == "and":
            self._take()
            node = ("and", node, self._parse_unary())
        return node

    def _parse_unary(self) -> Any:
        token = self._peek()
        if token == "not":
            self._take()
            return ("not", self._parse_unary())
        if token == "lparen":
            self._take()
            node = self._parse_iff()
            self._take("rparen")
            return node
        if token == "identifier":
            return ("var", self._take()[1])
        if token in {"true", "false"}:
            return (token,)
        if token is None:
            raise LogicSyntaxError("Unexpected end of formula")
        raise LogicSyntaxError(f"Expected variable, constant, negation, or parenthesis; got {self.tokens[self.index][1]}")


def _evaluate(tree: Any, values: dict[str, bool]) -> bool:
    op = tree[0]
    if op == "var":
        return values[tree[1]]
    if op == "true":
        return True
    if op == "false":
        return False
    if op == "not":
        return not _evaluate(tree[1], values)
    left = _evaluate(tree[1], values)
    right = _evaluate(tree[2], values)
    if op == "and":
        return left and right
    if op == "or":
        return left or right
    if op == "implies":
        return (not left) or right
    if op == "iff":
        return left == right
    raise LogicSyntaxError("Unsupported expression node")


def _compile(expression: str) -> tuple[Any, set[str]]:
    tree = _Parser(_tokenize(expression)).parse()
    variables: set[str] = set()

    def collect(node: Any) -> None:
        if node[0] == "var":
            variables.add(node[1])
        else:
            for child in node[1:]:
                if isinstance(child, tuple):
                    collect(child)

    collect(tree)
    return tree, variables


def evaluate_argument(premises: list[str], conclusion: str) -> dict[str, Any]:
    """Check consistency and entailment for explicit propositional formulas.

    The result is a symbolic check only; it is not evidence that premises are true.
    """
    if not isinstance(premises, list) or len(premises) > 50:
        raise LogicSyntaxError("Premises must be a list containing at most 50 formulas")
    formulas = [*premises, conclusion]
    if any(not isinstance(formula, str) for formula in formulas):
        raise LogicSyntaxError("Every premise and the conclusion must be a string")
    if sum(len(formula) for formula in formulas) > _MAX_TOTAL_FORMULA_LENGTH:
        raise LogicSyntaxError("Combined formulas exceed the maximum total length")
    conclusion_tree, variables = _compile(conclusion)
    premise_trees = []
    for premise in premises:
        tree, names = _compile(premise)
        premise_trees.append(tree)
        variables.update(names)
    if len(variables) > _MAX_VARIABLES:
        raise LogicSyntaxError(f"At most {_MAX_VARIABLES} distinct variables are supported")
    names = sorted(variables)
    satisfying_premises = 0
    counterexample: dict[str, bool] | None = None
    for bits in product((False, True), repeat=len(names)):
        assignment = dict(zip(names, bits))
        if all(_evaluate(tree, assignment) for tree in premise_trees):
            satisfying_premises += 1
            if not _evaluate(conclusion_tree, assignment) and counterexample is None:
                counterexample = assignment
    if satisfying_premises == 0:
        status = "inconsistent_premises"
        entailed = False
    elif counterexample is None:
        status = "entailed"
        entailed = True
    else:
        status = "not_entailed"
        entailed = False
    return {
        "status": status,
        "premises_consistent": satisfying_premises > 0,
        "conclusion_entailed": entailed,
        "variables": names,
        "assignments_checked": 2 ** len(names),
        "premise_satisfying_assignments": satisfying_premises,
        "counterexample": counterexample,
        "scope": "symbolic_only_premises_are_not_real_world_verified",
    }
