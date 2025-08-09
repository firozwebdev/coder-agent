"""Text processing utilities."""

import re
from typing import List, Tuple, Dict, Any
from pathlib import Path


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: Text to chunk
        chunk_size: Maximum size of each chunk
        overlap: Number of characters to overlap between chunks
    
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # If this is not the last chunk, try to break at a word boundary
        if end < len(text):
            # Look for the last space within the chunk
            last_space = text.rfind(' ', start, end)
            if last_space > start:
                end = last_space
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start position with overlap
        start = max(start + 1, end - overlap)
        
        # Avoid infinite loop
        if start >= len(text):
            break
    
    return chunks


def extract_code_blocks(text: str) -> List[Dict[str, str]]:
    """
    Extract code blocks from text.
    
    Args:
        text: Text containing code blocks
    
    Returns:
        List of dictionaries with 'language' and 'code' keys
    """
    # Pattern for fenced code blocks
    pattern = r'```(\w+)?\n(.*?)\n```'
    matches = re.findall(pattern, text, re.DOTALL)
    
    code_blocks = []
    for language, code in matches:
        code_blocks.append({
            'language': language or 'text',
            'code': code.strip()
        })
    
    return code_blocks


def remove_code_blocks(text: str) -> str:
    """
    Remove code blocks from text, keeping only natural language.
    
    Args:
        text: Text containing code blocks
    
    Returns:
        Text with code blocks removed
    """
    # Remove fenced code blocks
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    
    # Remove inline code
    text = re.sub(r'`[^`]+`', '', text)
    
    # Clean up extra whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = text.strip()
    
    return text


def estimate_tokens(text: str) -> int:
    """
    Estimate the number of tokens in text.
    
    Args:
        text: Input text
    
    Returns:
        Estimated token count
    """
    # Rough approximation: 1 token ≈ 4 characters for English text
    return len(text) // 4


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """
    Truncate text to approximately max_tokens.
    
    Args:
        text: Input text
        max_tokens: Maximum number of tokens
    
    Returns:
        Truncated text
    """
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    
    # Try to break at a sentence boundary
    truncated = text[:max_chars]
    last_period = truncated.rfind('.')
    last_newline = truncated.rfind('\n')
    
    break_point = max(last_period, last_newline)
    if break_point > max_chars * 0.8:  # If we found a good break point
        return text[:break_point + 1]
    else:
        return text[:max_chars]


def clean_filename(filename: str) -> str:
    """
    Clean filename for safe filesystem usage.
    
    Args:
        filename: Original filename
    
    Returns:
        Cleaned filename
    """
    # Remove or replace invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove leading/trailing spaces and dots
    filename = filename.strip(' .')
    
    # Limit length
    if len(filename) > 255:
        name, ext = Path(filename).stem, Path(filename).suffix
        max_name_len = 255 - len(ext)
        filename = name[:max_name_len] + ext
    
    return filename


def extract_imports(code: str, language: str = "python") -> List[str]:
    """
    Extract import statements from code.
    
    Args:
        code: Source code
        language: Programming language
    
    Returns:
        List of import statements
    """
    imports = []
    
    if language.lower() == "python":
        # Match import statements
        import_pattern = r'^(import\s+\S+|from\s+\S+\s+import\s+.+)$'
        for line in code.split('\n'):
            line = line.strip()
            if re.match(import_pattern, line):
                imports.append(line)
    
    elif language.lower() in ["javascript", "typescript"]:
        # Match import/require statements
        patterns = [
            r'^import\s+.+from\s+[\'"].+[\'"]',
            r'^const\s+.+=\s+require\([\'"].+[\'"]\)',
            r'^import\s+[\'"].+[\'"]'
        ]
        for line in code.split('\n'):
            line = line.strip()
            for pattern in patterns:
                if re.match(pattern, line):
                    imports.append(line)
                    break
    
    return imports


def calculate_complexity_score(text: str) -> float:
    """
    Calculate a simple complexity score for text.
    
    Args:
        text: Input text
    
    Returns:
        Complexity score between 0 and 1
    """
    factors = {
        'length': min(len(text) / 10000, 1.0) * 0.3,
        'code_blocks': min(len(extract_code_blocks(text)) / 10, 1.0) * 0.4,
        'technical_terms': 0.0,
        'nested_structures': 0.0
    }
    
    # Count technical terms
    technical_patterns = [
        r'\b(class|function|def|import|from|async|await)\b',
        r'\b(API|HTTP|JSON|XML|SQL|REST)\b',
        r'\b(algorithm|optimization|performance|scalability)\b'
    ]
    
    technical_count = 0
    for pattern in technical_patterns:
        technical_count += len(re.findall(pattern, text, re.IGNORECASE))
    
    factors['technical_terms'] = min(technical_count / 20, 1.0) * 0.2
    
    # Count nested structures (brackets, braces)
    nesting_chars = text.count('{') + text.count('[') + text.count('(')
    factors['nested_structures'] = min(nesting_chars / 50, 1.0) * 0.1
    
    return sum(factors.values())
