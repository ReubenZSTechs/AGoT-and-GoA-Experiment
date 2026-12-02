"""
Majority vote over several answers (used by SC-CoT, self-consistency; Wang et al., 2023).

Answers that mean the same thing are written differently ("(B)", "B", "b"; "The Beatles", "beatles"),
so each answer is first NORMALISED, then the most frequent normalised answer wins:

    ["B", "(b)", "C", "B.", "A"]  ->  normalised ["B", "B", "C", "B", "A"]  ->  winner "B" (3 of 5 votes)

Tie: the group with the highest mean confidence wins; if that is also equal, the answer seen first.
"""
import re
import string
from collections import defaultdict

ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalise_for_vote(answer: str) -> str:
    """
    One canonical form per answer:
        multiple choice   "(B)", "b", "Option B"   -> "B"
        5x5 crossword      "ABCDE FGHIJ ..."        -> "ABCDEFGHIJ..."  (25 letters)
        anything else      lower case, no punctuation, no articles, single spaces
    """
    text = " ".join(str(answer or "").split())
    choice = re.fullmatch(r"\(?(?:option\s+|answer\s*:?\s*)?([A-Da-d])\)?\.?", text, flags=re.IGNORECASE)
    if choice:
        return choice.group(1).upper()
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) == 5 and all(len(word) == 5 for word in words):
        return "".join(words).upper()
    text = text.lower()
    text = "".join(char for char in text if char not in set(string.punctuation) or char in "+-*/()")
    text = ARTICLES.sub(" ", text)
    return " ".join(text.split())


def majority_vote(candidates: list[dict]) -> tuple[dict | None, dict]:
    """
    candidates: [{"final_answer": ..., "confidence": ...}, ...]   (failed candidates already removed)

    Returns (winner, details):
        winner   the first candidate of the winning group (its own wording is kept)
        details  {"votes": {normalised answer: count}, "agreement": share of votes for the winner,
                  "distinct_answers": number of different normalised answers}
    """
    if not candidates:
        return None, {"votes": {}, "agreement": None, "distinct_answers": 0}

    groups: dict[str, list[int]] = defaultdict(list)          # normalised answer -> candidate positions
    for position, candidate in enumerate(candidates):
        groups[normalise_for_vote(candidate.get("final_answer", ""))].append(position)

    def mean_confidence(positions: list[int]) -> float:
        values = [candidates[p].get("confidence") for p in positions]
        values = [float(v) for v in values if isinstance(v, (int, float))]
        return sum(values) / len(values) if values else 0.0

    # most votes first, then highest mean confidence, then the earliest answer
    best = max(groups, key=lambda key: (len(groups[key]), mean_confidence(groups[key]), -groups[key][0]))
    details = {
        "votes": {key: len(positions) for key, positions in groups.items()},
        "agreement": round(len(groups[best]) / len(candidates), 4),
        "distinct_answers": len(groups),
    }
    return candidates[groups[best][0]], details
