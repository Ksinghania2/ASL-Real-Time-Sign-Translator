"""Word/sentence builder from predicted ASL letters."""

from __future__ import annotations

from typing import Callable, List, Optional


class SentenceBuilder:
    """Accumulates letters into words and sentences."""

    def __init__(self, on_word_complete: Optional[Callable[[str], None]] = None):
        self._letters: List[str] = []
        self._words: List[str] = []
        self.on_word_complete = on_word_complete

    def add_letter(self, letter: str) -> None:
        if letter == "space":
            self._finalize_word()
        elif letter == "del":
            self._backspace()
        elif letter == "nothing":
            return
        else:
            self._letters.append(letter.upper())

    def _finalize_word(self) -> None:
        if self._letters:
            word = "".join(self._letters)
            self._words.append(word)
            self._letters = []
            if self.on_word_complete:
                self.on_word_complete(word)

    def _backspace(self) -> None:
        if self._letters:
            self._letters.pop()
        elif self._words:
            last = self._words.pop()
            self._letters = list(last[:-1]) if last else []

    def current_word(self) -> str:
        return "".join(self._letters)

    def sentence(self) -> str:
        parts = self._words + ([self.current_word()] if self._letters else [])
        return " ".join(parts)

    def reset(self) -> None:
        self._letters.clear()
        self._words.clear()

    def words(self) -> List[str]:
        return list(self._words)