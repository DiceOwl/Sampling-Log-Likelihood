from typing import Optional, List, Dict, Any, Tuple


def extract_tag_content(text: str, opening_tag: str, closing_tag: str, strict: bool=True) -> Optional[str]:
    """
    Extract content enclosed by opening and closing tags.

    Returns the content between the first occurrence of opening_tag
    and the first occurrence of closing_tag after it.
    Returns None if tags are not found in the correct order.

    Args:
        text: The input string to search
        opening_tag: The opening tag string
        closing_tag: The closing tag string
        strict: If False, will return the entire content after opening_tag if closing_tag not found, else require closing_tag

    Returns:
        The enclosed content or None if not found
    """
    before, content, after = extract_tag_sections(text, opening_tag, closing_tag)
    if content is None:
        return None
    if after is None and strict:
        return None
    return content


def extract_tag_sections(text: str, opening_tag: str, closing_tag: str) -> Tuple[str, Optional[str], str]:
    """
    Extract content before, inside, and after tag-enclosed content.

    Returns a tuple of (before, enclosed, after) where:
    - before: text before the opening tag, or everything if not found
    - enclosed: content between opening and closing tags, None if opening not found, everything after if no closing tag
    - after: text after the closing tag, None if not found

    Args:
        text: The input string to search
        opening_tag: The opening tag string
        closing_tag: The closing tag string

    Returns:
        Tuple of (before, enclosed, after)
    """
    start_idx = text.find(opening_tag)
    if start_idx == -1:
        return text, None, None
    before = text[:start_idx]
    content_start = start_idx + len(opening_tag)
    end_idx = text.find(closing_tag, content_start)
    if end_idx == -1:
        return before, content_start, None
    enclosed = text[content_start:end_idx]
    after = text[end_idx + len(closing_tag):]
    return before, enclosed, after