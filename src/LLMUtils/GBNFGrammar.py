"""
GBNF Grammar Foundation Module.

This module provides the foundational classes and utilities for building
GBNF (GGML BNF) grammars to constrain LLM output.
"""

from typing import Optional, Iterable, Union
from dataclasses import dataclass


@dataclass(frozen=True)
class EscapedString:
    """
    A string that has been escaped for use in GBNF grammar.
    
    This class handles escaping of special characters for GBNF string literals.
    Once escaped, the string can be safely used in grammar definitions.
    """
    value: str
    
    def __init__(self, s: Union[str, 'EscapedString']):
        """
        Create an escaped string from a regular string or return an already escaped string.
        
        Handles:
        - Backslash (\\)
        - Double quote (")
        - Newline (\n)
        - Carriage return (\r)
        - Tab (\t)
        - Control characters
        """
        if isinstance(s, EscapedString):
            object.__setattr__(self, 'value', s.value)
            return
        # First escape backslashes, then other characters
        s = s.replace("\\", "\\\\")  # Must be first
        s = s.replace('"', '\\"')
        s = s.replace("\n", "\\n")
        s = s.replace("\r", "\\r")
        s = s.replace("\t", "\\t")
        # Remove other control characters that might break the grammar
        s = ''.join(char for char in s if ord(char) >= 32 or char in "\n\r\t")
        object.__setattr__(self, 'value', s)
    
    def __str__(self) -> str:
        return self.value
    
    def __repr__(self) -> str:
        return f"EscapedString({self.value!r})"


@dataclass(frozen=True)
class GrammarRule:
    """
    A single GBNF rule: name ::= definition
    """
    name: str
    definition: str
    
    def to_string(self) -> str:
        """Serialize the rule to GBNF format."""
        return f'{self.name} ::= {self.definition}'
    
    def __str__(self):
        return self.to_string()
    
    @classmethod
    def from_string(cls, rule_string: str) -> 'GrammarRule':
        """
        Parse a GrammarRule from a string in the format 'name ::= definition'.
        
        Args:
            rule_string: A string containing a GBNF rule
            
        Returns:
            A GrammarRule instance
            
        Raises:
            ValueError: If the string is not in valid 'name ::= definition' format
        """
        # Find the ::= separator
        if '::=' not in rule_string:
            raise ValueError(f"Invalid rule format: '{rule_string}'. Expected 'name ::= definition'")
        
        # Split on first ::= only
        name_part, definition_part = rule_string.split('::=', 1)
        name = name_part.strip()
        definition = definition_part.strip()
        
        if not name:
            raise ValueError(f"Rule name cannot be empty in: '{rule_string}'")
        
        return cls(name=name, definition=definition)
    
    @classmethod
    def literal(cls, name: str, content: Union[EscapedString, str]) -> 'GrammarRule':
        """
        Create a GrammarRule from a rule name and string literal, escaping when needed.
        
        Args:
            name: The rule name
            content: The string literal to use as the rule definition
            
        Returns:
            A GrammarRule with the content as an escaped string literal
        """
        escaped = EscapedString(content)
        return cls(name=name, definition=f'"{escaped.value}"')


@dataclass(frozen=True)
class GrammarPart:
    """
    A collection of grammar rules that form a logical unit.
    Can be combined with other parts or individual rules.
    """
    rules: tuple[GrammarRule, ...]
    
    def __init__(self, rules: Iterable[GrammarRule]):
        object.__setattr__(self, 'rules', tuple(rules))
    
    def __add__(self, other: Union['GrammarPart', GrammarRule]) -> 'GrammarPart':
        """
        Combine this grammar part with another part or a single rule.
        
        Args:
            other: Another GrammarPart or a single GrammarRule to append
            
        Returns:
            A new GrammarPart containing all rules
        """
        if isinstance(other, GrammarRule):
            return GrammarPart(self.rules + (other,))
        elif isinstance(other, GrammarPart):
            return GrammarPart(self.rules + other.rules)
        else:
            return NotImplemented
    
    def __radd__(self, other: GrammarRule) -> 'GrammarPart':
        """Support GrammarRule + GrammarPart syntax."""
        if isinstance(other, GrammarRule):
            return GrammarPart((other,) + self.rules)
        return NotImplemented
    
    def to_string(self) -> str:
        """Serialize all rules to GBNF format."""
        return '\n'.join(rule.to_string() for rule in self.rules)
    
    def get_rule_names(self) -> set[str]:
        """Get all rule names defined in this part."""
        return {rule.name for rule in self.rules}


# Type alias for parts that can be either a GrammarPart or a single GrammarRule
GrammarPartLike = Union[GrammarPart, GrammarRule]


@dataclass(frozen=True)
class Grammar:
    """
    A complete, validatable GBNF grammar with a root rule.
    """
    root: GrammarRule
    parts: tuple[GrammarPart, ...]
    
    def __init__(self, root: GrammarRule, parts: Iterable[GrammarPartLike] = None):
        object.__setattr__(self, 'root', root)
        # Convert any GrammarRules to GrammarParts
        normalized_parts = []
        if parts:
            for part in parts:
                if isinstance(part, GrammarRule):
                    normalized_parts.append(GrammarPart([part]))
                else:
                    normalized_parts.append(part)
        object.__setattr__(self, 'parts', tuple(normalized_parts))
    
    def to_string(self) -> str:
        """Serialize the complete grammar to GBNF format."""
        lines = [self.root.to_string()]
        for part in self.parts:
            if part.rules:  # Only add non-empty parts
                lines.append(part.to_string())
        return '\n\n'.join(lines)
    
    def all_rules(self) -> set[str]:
        """Get all defined rule names including the root."""
        names = {self.root.name}
        for part in self.parts:
            names.update(part.get_rule_names())
        return names
