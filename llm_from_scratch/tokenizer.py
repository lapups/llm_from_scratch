from collections.abc import Iterable, Iterator
from functools import lru_cache

import regex as re

from llm_from_scratch.bpe_tokenizer import PAT, load_vocab_and_merges, merge_word


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
        cache_size: int = 200_000,
    ):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(dict.fromkeys(special_tokens or []))

        self.token_to_id = {token: token_id for token_id, token in self.vocab.items()}
        for special in self.special_tokens:
            special_bytes = special.encode("utf-8")
            if special_bytes not in self.token_to_id:
                new_id = max(self.vocab) + 1 if self.vocab else 0
                self.vocab[new_id] = special_bytes
                self.token_to_id[special_bytes] = new_id

        self.merge_rank = {pair: rank for rank, pair in enumerate(self.merges)}
        self.pretoken_re = re.compile(PAT)

        if self.special_tokens:
            longest_first = sorted(self.special_tokens, key=len, reverse=True)
            self.special_re = re.compile("(" + "|".join(re.escape(t) for t in longest_first) + ")")
            self.max_special_len = len(longest_first[0])
        else:
            self.special_re = None
            self.max_special_len = 0

        self._encode_pretoken = lru_cache(maxsize=cache_size)(self._bpe)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        vocab, merges = load_vocab_and_merges(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _bpe(self, pretoken: str) -> tuple[int, ...]:
        """Apply the merges to one pre-token, always taking the earliest-learned merge first."""
        word = tuple(bytes([b]) for b in pretoken.encode("utf-8"))
        while len(word) > 1:
            best_rank = None
            best_pair = None
            for pair in zip(word, word[1:]):
                rank = self.merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            word = merge_word(word, best_pair, best_pair[0] + best_pair[1])
        return tuple(self.token_to_id[token] for token in word)

    def _split_special(self, text: str) -> Iterator[tuple[str, bool]]:
        """Yields (piece, is_special_token) in order. Longest special tokens win."""
        if self.special_re is None:
            if text:
                yield text, False
            return
        for i, piece in enumerate(self.special_re.split(text)):
            if piece:
                yield piece, i % 2 == 1

    def encode_pieces(self, text: str) -> Iterator[tuple[int, ...]]:
        """Token IDs for `text`, one tuple per pre-token or special token."""
        for piece, is_special in self._split_special(text):
            if is_special:
                yield (self.token_to_id[piece.encode("utf-8")],)
            else:
                for match in self.pretoken_re.finditer(piece):
                    yield self._encode_pretoken(match.group())

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece_ids in self.encode_pieces(text):
            ids.extend(piece_ids)
        return ids

    def _hold_point(self, text: str) -> int:
        """Text from this position on might still become (part of) a special token."""
        hold = len(text)
        if self.special_re is None:
            return hold
        # A suffix that could still grow into a (longer) special token must wait.
        for j in range(min(len(text), self.max_special_len), 0, -1):
            suffix = text[-j:]
            if any(len(t) > j and t.startswith(suffix) for t in self.special_tokens):
                hold = len(text) - j
                break
        # A special token that straddles the hold point must wait too.
        for match in self.special_re.finditer(text):
            if match.start() < hold < match.end():
                hold = match.start()
                break
        return hold

    def _final_pieces(self, text: str) -> tuple[list[tuple[int, ...]], int]:
        """Token IDs for the part of `text` whose encoding cannot change when more text arrives,
        and how many characters that part covers. Pre-tokens come from scanning `text` itself,
        so each one sees the same following character it would see in the full text."""
        hold = self._hold_point(text)
        pieces = []
        pos = 0
        if self.special_re is not None:
            for match in self.special_re.finditer(text, 0, hold):
                for pre in self.pretoken_re.finditer(text, pos, match.start()):
                    pieces.append(self._encode_pretoken(pre.group()))
                pieces.append((self.token_to_id[match.group().encode("utf-8")],))
                pos = match.end()
        last = None
        for pre in self.pretoken_re.finditer(text, pos, hold):
            if last is not None:
                pieces.append(self._encode_pretoken(last.group()))
            last = pre
        # The last pre-token may still grow (a run of spaces, letters or digits), so it waits.
        consumed = last.start() if last is not None else hold
        return pieces, consumed

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            pieces, consumed = self._final_pieces(buffer)
            for piece_ids in pieces:
                yield from piece_ids
            buffer = buffer[consumed:]
        for piece_ids in self.encode_pieces(buffer):
            yield from piece_ids

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
