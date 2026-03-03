"""
GBNF Grammar Generator for LLM Markdown Block Generation.

This module generates GBNF (GGML BNF) grammars to constrain LLM output
when generating markdown blocks with specific structure requirements.
"""

from typing import Optional
from .GBNFGrammar import (
    EscapedString,
    GrammarRule,
    GrammarPart,
    Grammar,
)


def markdown_heading_grammar(heading: str, heading_level: int) -> GrammarRule:
    """
    Returns:
        GrammarPart for "block-heading ::= ..."
    """
    if not 1 <= heading_level <= 6:
        raise ValueError(f"heading_level must be between 1 and 6, got {heading_level}")
    
    hashes = "#" * heading_level
    escaped_heading = EscapedString(heading)
    
    return GrammarRule(
        name='block-heading',
        definition=f'"\\n{hashes} {escaped_heading}\\n"'
    )


def markdown_text_grammar(text: Optional[str], text_allowed: bool) -> GrammarPart:
    """
    Generate grammar rules for text content.
    
    Args:
        text: The expected text content (start of text if text_allowed=True)
        text_allowed: Whether additional text can follow the expected content
    
    Returns:
        GrammarPart for "block-text ::= ..."
    """
    # Grammar component: text-line forbids markdown headings
    # We allow: empty lines, lines not starting with # or `
    text_line_rule = GrammarRule(
        name='text-line',
        definition='"\\n" | [^#`\\n\n \t\r] [^\\n]* "\\n"'
    )
    
    if text is None or text == "":
        # No specific text required
        if text_allowed:
            text_block_rule = GrammarRule(
                name='block-text',
                definition='text-line*'
            )
        else:
            text_block_rule = GrammarRule(
                name='block-text',
                definition='"\\n"*'
            )
    else:
        escaped_text = EscapedString(text)
        
        if text_allowed:
            # Fixed start, then continuation forbidding markdown headings
            text_block_rule = GrammarRule(
                name='block-text',
                definition=f'"{escaped_text}" text-line* "\\n"'
            )
        else:
            # Fixed text only, no continuation (except newlines, to make sure that a following block-code can start on a new line)
            text_block_rule = GrammarRule(
                name='block-text',
                definition=f'"{escaped_text}" "\\n"'
            )
    
    return GrammarPart([text_block_rule, text_line_rule])


def markdown_code_grammar(
    code: Optional[str],
    code_allowed: bool,
    code_lang: Optional[str]
) -> GrammarPart:
    """
    Generate grammar rules for code block content.
    
    Args:
        code: The expected code content (start of code if code_allowed=True)
        code_allowed: Whether additional code can follow the expected content
        code_lang: The expected language identifier for the code block
    
    Returns:
        GrammarPart for "block-code ::= ...", plus the markdown block-code definition
    """
    # Determine language part of fence
    lang_part = code_lang if code_lang else ""
    
    if (code is None or code == "") and code_allowed is False:
        # No code block expected - block-code must be empty. Enforce newline to prevent LLM going of the rails in non-standard text continuation
        return GrammarPart([
            GrammarRule(name='block-code', definition='"\\n"')
        ])
    
    escaped_code = EscapedString(code or "")
    
    if code_allowed:
        # Fixed start, then free continuation
        code_block_rule = GrammarRule(
            name='block-code',
            definition=f'"```{lang_part}\\n" "{escaped_code}" code-continuation "\\n```" "\\n\\n"'
        )
        code_continuation_rule = GrammarRule(
            name='code-continuation',
            definition='non-backtick*'
        )
        non_backtick_rule = GrammarRule(
            name='non-backtick',
            definition='[^`] | "`" [^`] | "``" [^`]'
        )
        return GrammarPart([code_block_rule, code_continuation_rule, non_backtick_rule])
    else:
        # Fixed code only, no continuation
        code_block_rule = GrammarRule(
            name='block-code',
            definition=f'"```{lang_part}\\n" "{escaped_code}" ("\\n```" | "```") "\\n\\n"'
        )
        return GrammarPart([code_block_rule])


def generate_markdown_block_grammar(
    heading: str,
    heading_level: int = 2,
    text: Optional[str] = None,
    text_allowed: bool = True,
    code: Optional[str] = None,
    code_allowed: bool = True,
    code_lang: Optional[str] = None,
    prefix: Optional[str] = None
) -> Grammar:
    """
    Generate a GBNF grammar for constraining LLM output to a specific markdown block structure.
    
    Args:
        heading: The exact heading text (e.g., "Installation")
        heading_level: The heading level (1-6), default 2 (##)
        text: If provided, the text must start with this content. Use None for no constraint.
        text_allowed: If True, text can continue beyond the fixed prefix. If False, text must exactly match.
        code: If provided, the code must start with this content. Use None for no code block.
        code_allowed: If True, code can continue beyond the fixed prefix. If False, code must exactly match.
        code_lang: The language identifier for the code block (e.g., "python", "bash")
    
    Returns:
        A complete Grammar object that can be serialized and passed to LLM APIs supporting grammar constraints.
    """
 
    prefix_part = GrammarRule.literal(name='prefix', content=prefix or "\\n")

    heading_part = markdown_heading_grammar(heading, heading_level)
    
    root_rule = GrammarRule(
        name='root',
        definition=f'prefix block-heading "\\n" block-content eos-signal'
    )
    
    block_content_part = GrammarPart([
        GrammarRule(name='block-content', definition='block-text block-code')
    ])
    
    text_part = markdown_text_grammar(text, text_allowed)
    
    code_part = markdown_code_grammar(code, code_allowed, code_lang)
    
    # EOS signal part
    eos_part = GrammarPart([
        GrammarRule(name='eos-signal', definition='"###### <eos>" | "<eos>"')
    ])
    
    return Grammar(
        root=root_rule,
        parts=[prefix_part, heading_part, block_content_part, text_part, code_part, eos_part]
    )
