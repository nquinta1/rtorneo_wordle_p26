"""Estrategia Wordle para nquinta1.

Usa una estrategia híbrida:
- Filtra candidatos con el historial de feedback.
- Usa entropía para maximizar información.
- Usa probabilidades en modo frequency.
- Cambia a explotación cuando quedan pocos candidatos.

Estrategia híbrida basada en teoría de la información.

Características:
- Maximización de entropía esperada.
- Exploración/explotación adaptativa.
- Uso de probabilidades en modo frequency.
- Penalización de letras repetidas.
- Selección heurística del espacio de búsqueda.
- Cache de feedback para optimización.

Objetivo:
Minimizar el número esperado de intentos y maximizar
la reducción del espacio de candidatos.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from strategy import Strategy, GameConfig
from wordle_env import feedback, filter_candidates


class MiEstrategia_nquinta1(Strategy):

    @property
    def name(self) -> str:
        return "MiEstrategia_nquinta1"

    def begin_game(self, config: GameConfig) -> None:
        self._config = config
        self._vocab = list(config.vocabulary)
        self._L = config.word_length
        self._mode = config.mode

        if config.mode == "frequency":
            self._p = dict(config.probabilities)
        else:
            self._p = {w: 1.0 for w in self._vocab}

        self._fb_cache = {}

    def guess(self, history: list[tuple[str, tuple[int, ...]]]) -> str:
        candidates = self._vocab

        for g, pat in history:
            candidates = filter_candidates(candidates, g, pat)

        if len(candidates) == 1:
            return candidates[0]

        if not history:
            opening_words = {
                4: "peso",
                5: "pareo",
                6: "aires",
            }

            opener = opening_words.get(self._L)

            if opener and opener in self._vocab:
                return opener

            return self._best_cover_word(candidates)

        if len(candidates) <= 2:
            return max(candidates, key=lambda w: self._p.get(w, 1.0))

        if len(candidates) > 10:
            if self._mode == "uniform":
                search_space = self._select_search_space(candidates, limit=800)
            else:
                search_space = self._select_search_space(candidates, limit=500)
        else:
            search_space = candidates

        best_word = candidates[0]
        best_score = -1.0

        for guess_word in search_space:
            entropy = self._expected_entropy(guess_word, candidates)
            probability_bonus = self._p.get(guess_word, 0.0)

            if guess_word in candidates:
                candidate_bonus = 0.02
            else:
                candidate_bonus = 0.0

            if self._mode == "frequency":
                score = entropy + (0.50 * probability_bonus) + candidate_bonus
            else:
                score = entropy + candidate_bonus

            if score > best_score:
                best_score = score
                best_word = guess_word

        return best_word

    def _select_search_space(self, candidates, limit=400):
        """Reduce el espacio de búsqueda para evitar timeouts."""

        scored_words = []

        letter_counts = Counter()
        position_counts = [Counter() for _ in range(self._L)]

        for w in candidates:
            letter_counts.update(set(w))
            for i, c in enumerate(w):
                position_counts[i][c] += 1

        for w in self._vocab:
            unique_letters = len(set(w))
            repeat_penalty = len(w) - unique_letters

            letter_score = sum(letter_counts[c] for c in set(w))
            position_score = sum(position_counts[i][c] for i, c in enumerate(w))

            probability_score = self._p.get(w, 0.0)

            score = (
                letter_score
                + position_score
                + unique_letters * 2
                + probability_score * 10
                - repeat_penalty * 3
            )

            scored_words.append((score, w))

        scored_words.sort(reverse=True)

        top_words = [w for _, w in scored_words[:limit]]

        for w in candidates[:50]:
            if w not in top_words:
                top_words.append(w)

        return top_words

    def _feedback(self, guess, secret):
        key = (guess, secret)

        if key not in self._fb_cache:
            self._fb_cache[key] = feedback(guess, secret)

        return self._fb_cache[key]

    def _expected_entropy(self, guess, candidates):
        counts = defaultdict(float)
        total = 0.0

        for secret in candidates:
            weight = self._p.get(secret, 1.0)
            pat = self._feedback(guess, secret)
            counts[pat] += weight
            total += weight

        entropy = 0.0

        for weight in counts.values():
            p = weight / total

            if p > 0:
                entropy -= p * math.log2(p)

        return entropy

    def _best_cover_word(self, words):
        position_counts = [Counter() for _ in range(self._L)]

        for w in words:
            for i, c in enumerate(w):
                position_counts[i][c] += 1

        def score(w):
            unique_bonus = len(set(w)) * 2

            position_score = sum(
                position_counts[i][c]
                for i, c in enumerate(w)
            )

            repeat_penalty = len(w) - len(set(w))

            probability_bonus = self._p.get(w, 0.0) * 10

            return position_score + unique_bonus + probability_bonus - repeat_penalty * 3

        return max(words, key=score)