import re
import unicodedata


junk_line_break_chars = {
    "č",
    "ć",
    "\x00",
}


def clean_generated_text(text: str) -> str:
    for char in junk_line_break_chars:
        text = text.replace(char, "\n")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        char
        for char in text
        if char in {"\n", "\t"} or unicodedata.category(char)[0] != "C"
    )

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = remove_adjacent_duplicate_lines(text)
    text = remove_adjacent_duplicate_blocks(text)
    return text.strip()


def remove_adjacent_duplicate_lines(text: str) -> str:
    lines = text.split("\n")
    cleaned_lines: list[str] = []

    for line in lines:
        if cleaned_lines and cleaned_lines[-1] == line:
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def remove_adjacent_duplicate_blocks(text: str) -> str:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    cleaned_blocks: list[str] = []

    for block in blocks:
        if cleaned_blocks and cleaned_blocks[-1] == block:
            continue
        cleaned_blocks.append(block)

    return "\n\n".join(cleaned_blocks)
