"""TinyStories readers and simple language-model sequence generation.

Supported source formats:

* ``.jsonl`` / ``.ndjson`` with one object per line and a ``text`` field.
* ``.json`` containing either a list of objects/strings or a single object/string.
* plain text files split into stories by blank lines.

The tokenizer is deliberately basic: regex word/punctuation tokenization plus
a growing integer vocabulary. This is enough for small experiments without any
external ML or NLP libraries.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Protocol, Sequence


_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class SequenceExample:
    input_ids: list[int]
    target_ids: list[int]
    story_index: int
    offset: int


class Tokenizer(Protocol):
    @property
    def pad_id(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str, add_special: bool = True, update_vocab: bool = False) -> list[int]: ...

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str: ...


class WordTokenizer:
    pad_token = "<pad>"
    unk_token = "<unk>"
    bos_token = "<bos>"
    eos_token = "<eos>"

    def __init__(self, lowercase: bool = False) -> None:
        self.lowercase = lowercase
        self.token_to_id: dict[str, int] = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.bos_token: 2,
            self.eos_token: 3,
        }
        self.id_to_token: list[str] = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def tokenize(self, text: str) -> list[str]:
        if self.lowercase:
            text = text.lower()
        return _TOKEN_RE.findall(text)

    def fit(self, texts: Iterable[str]) -> None:
        for text in texts:
            for token in self.tokenize(text):
                self._add_token(token)

    def encode(self, text: str, add_special: bool = True, update_vocab: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special:
            ids.append(self.token_to_id[self.bos_token])

        for token in self.tokenize(text):
            if update_vocab:
                ids.append(self._add_token(token))
            else:
                ids.append(self.token_to_id.get(token, self.token_to_id[self.unk_token]))

        if add_special:
            ids.append(self.token_to_id[self.eos_token])
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        special = {self.pad_token, self.unk_token, self.bos_token, self.eos_token}
        tokens: list[str] = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.id_to_token):
                token = self.unk_token
            else:
                token = self.id_to_token[token_id]
            if skip_special and token in special:
                continue
            tokens.append(token)
        return " ".join(tokens)

    def _add_token(self, token: str) -> int:
        token_id = self.token_to_id.get(token)
        if token_id is not None:
            return token_id
        token_id = len(self.id_to_token)
        self.token_to_id[token] = token_id
        self.id_to_token.append(token)
        return token_id


class ByteTokenizer:
    """Byte-level tokenizer for TinyStories experiments below 10M parameters."""

    pad_id = 0
    bos_id = 1
    eos_id = 2
    byte_offset = 3
    vocab_size = 259

    def encode(self, text: str, add_special: bool = True, update_vocab: bool = False) -> list[int]:
        del update_vocab
        ids: list[int] = []
        if add_special:
            ids.append(self.bos_id)
        ids.extend(byte + self.byte_offset for byte in text.encode("utf-8"))
        if add_special:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        raw: list[int] = []
        for token_id in ids:
            if skip_special and token_id in {self.pad_id, self.bos_id, self.eos_id}:
                continue
            if self.byte_offset <= token_id < self.vocab_size:
                raw.append(token_id - self.byte_offset)
        return bytes(raw).decode("utf-8", errors="replace")


def iter_stories(
    paths: str | Path | Sequence[str | Path],
    text_key: str = "text",
    encoding: str = "utf-8",
) -> Iterator[str]:
    for path in _as_paths(paths):
        suffix = path.suffix.lower()
        if suffix in {".jsonl", ".ndjson"}:
            yield from _iter_jsonl_stories(path, text_key=text_key, encoding=encoding)
        elif suffix == ".json":
            yield from _iter_json_stories(path, text_key=text_key, encoding=encoding)
        else:
            yield from _iter_text_stories(path, encoding=encoding)


def iter_tinystories_sequences(
    paths: str | Path | Sequence[str | Path],
    tokenizer: Tokenizer | None = None,
    sequence_length: int = 128,
    stride: int | None = None,
    update_vocab: bool = True,
    drop_short: bool = False,
    text_key: str = "text",
    encoding: str = "utf-8",
) -> Iterator[SequenceExample]:
    """Yield fixed-length ``input_ids`` and next-token ``target_ids`` windows."""

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if stride is None:
        stride = sequence_length
    if stride <= 0:
        raise ValueError("stride must be positive")

    tokenizer = tokenizer or WordTokenizer()
    window_size = sequence_length + 1

    for story_index, story in enumerate(iter_stories(paths, text_key=text_key, encoding=encoding)):
        ids = tokenizer.encode(story, add_special=True, update_vocab=update_vocab)
        if len(ids) < 2:
            continue

        for offset in range(0, len(ids) - 1, stride):
            window = ids[offset : offset + window_size]
            if len(window) < window_size:
                if drop_short:
                    continue
                window = window + [tokenizer.pad_id] * (window_size - len(window))
            yield SequenceExample(
                input_ids=window[:-1],
                target_ids=window[1:],
                story_index=story_index,
                offset=offset,
            )


def _as_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(path) for path in paths]


def _iter_jsonl_stories(path: Path, text_key: str, encoding: str) -> Iterator[str]:
    with path.open("r", encoding=encoding) as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path!s}") from exc
            yield _story_text(value, text_key=text_key, path=path, line_no=line_no)


def _iter_json_stories(path: Path, text_key: str, encoding: str) -> Iterator[str]:
    with path.open("r", encoding=encoding) as file:
        value = json.load(file)

    if isinstance(value, list):
        for index, item in enumerate(value):
            yield _story_text(item, text_key=text_key, path=path, line_no=index + 1)
    else:
        yield _story_text(value, text_key=text_key, path=path, line_no=1)


def _iter_text_stories(path: Path, encoding: str) -> Iterator[str]:
    buffer: list[str] = []
    with path.open("r", encoding=encoding) as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                if buffer:
                    yield " ".join(buffer)
                    buffer.clear()
                continue
            buffer.append(line)

    if buffer:
        yield " ".join(buffer)


def _story_text(value: object, text_key: str, path: Path, line_no: int) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get(text_key), str):
        return value[text_key]
    raise ValueError(f"Expected a story string or a dict with {text_key!r} at {path!s}:{line_no}")
