"""
Scoring a method's `final_answer` against the gold answer.

Every scorer returns a dict of numbers in [0, 1] and always contains "score", the PRIMARY
per-item accuracy used for the headline comparison:

    gpqa        score = exact letter match
    hotpotqa    score = exact match (SQuAD normalisation), plus token "f1"
    morehopqa   same as hotpotqa
    hybridqa    same as hotpotqa
    game24      score = valid solution (uses each number exactly once, equals 24)
    crosswords  score = word accuracy over the 10 words, plus "letter_acc" and "solved"
"""
import ast
import re
import string
from collections import Counter
from fractions import Fraction

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}


# =========================================================
# SHORT-ANSWER QA (SQuAD / HotpotQA official normalisation + number words)
# =========================================================
def normalize_answer(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)                    # 1,000 -> 1000
    text = "".join(char for char in text if char not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    tokens = [NUMBER_WORDS.get(token, token) for token in text.split()]
    return " ".join(tokens)


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens, gold_tokens = normalize_answer(prediction).split(), normalize_answer(gold).split()
    # HotpotQA rule: yes/no/noanswer only count when they match exactly
    for special in ("yes", "no", "noanswer"):
        if (normalize_answer(prediction) == special or normalize_answer(gold) == special) and pred_tokens != gold_tokens:
            return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred_tokens), overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score_short_answer(prediction: str, gold: str) -> dict:
    em = exact_match(prediction, gold)
    return {"score": em, "em": em, "f1": token_f1(prediction, gold)}


# =========================================================
# GPQA (multiple choice)
# =========================================================
def extract_choice(prediction: str) -> str | None:
    text = str(prediction or "").strip().upper()
    match = re.match(r"^\(?([ABCD])\b", text) or re.search(r"\b(?:ANSWER|OPTION)\s*(?:IS\s*)?:?\s*\(?([ABCD])\b", text) \
        or re.search(r"\(([ABCD])\)", text) or re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else None


def score_gpqa(prediction: str, gold: str) -> dict:
    choice = extract_choice(prediction)
    return {"score": float(choice == gold.strip().upper()), "parsed": float(choice is not None)}


# =========================================================
# GAME OF 24
# =========================================================
ALLOWED_OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                     ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def clean_expression(prediction: str) -> str:
    text = str(prediction or "").strip().strip("`$ ").replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"(?<=[\d)\s])[xX](?=[\s\d(])", "*", text)
    if "=" in text:                                   # "(10-4)*(5-1) = 24" or "24 = ..."
        sides = [side.strip() for side in text.split("=") if side.strip()]
        candidates = [side for side in sides if side != "24"]
        text = candidates[0] if candidates else sides[0]
    return text


def evaluate_expression(node: ast.AST, used: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body, used)
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
        left, right = evaluate_expression(node.left, used), evaluate_expression(node.right, used)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError
        return ALLOWED_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used.append(node.value)
        return Fraction(node.value)
    raise ValueError(f"not allowed in a Game-of-24 expression: {ast.dump(node)[:60]}")


def score_game24(prediction: str, numbers: list[int]) -> dict:
    expression = clean_expression(prediction)
    try:
        used: list[int] = []
        value = evaluate_expression(ast.parse(expression, mode="eval"), used)
    except Exception:
        return {"score": 0.0, "parsed": 0.0}
    valid_numbers = sorted(used) == sorted(int(number) for number in numbers)
    return {"score": float(valid_numbers and value == 24), "parsed": 1.0}


# =========================================================
# MINI CROSSWORDS (5x5)
# =========================================================
def extract_grid(prediction: str) -> str | None:
    """25 letters, row by row, or None when no 5x5 grid can be read."""
    text = str(prediction or "").upper()
    words = re.findall(r"[A-Z]+", text)
    five_letter = [word for word in words if len(word) == 5]
    if len(five_letter) >= 5:
        return "".join(five_letter[:5])
    letters = "".join(words)
    return letters if len(letters) == 25 else None


def grid_words(grid: str) -> list[str]:
    rows = [grid[row * 5:(row + 1) * 5] for row in range(5)]
    columns = ["".join(grid[row * 5 + column] for row in range(5)) for column in range(5)]
    return rows + columns


def score_crosswords(prediction: str, gold_letters: str) -> dict:
    grid = extract_grid(prediction)
    if grid is None:
        return {"score": 0.0, "letter_acc": 0.0, "word_acc": 0.0, "solved": 0.0, "parsed": 0.0}
    letter_acc = sum(a == b for a, b in zip(grid, gold_letters)) / 25
    word_acc = sum(a == b for a, b in zip(grid_words(grid), grid_words(gold_letters))) / 10
    return {"score": word_acc, "letter_acc": letter_acc, "word_acc": word_acc,
            "solved": float(grid == gold_letters), "parsed": 1.0}


# =========================================================
# DISPATCH
# =========================================================
def score(dataset: str, prediction: str, gold) -> dict:
    if dataset == "gpqa":
        return score_gpqa(prediction, gold)
    if dataset in ("hotpotqa", "morehopqa", "hybridqa"):
        return score_short_answer(prediction, gold)
    if dataset == "game24":
        return score_game24(prediction, gold)
    if dataset == "crosswords":
        return score_crosswords(prediction, gold)
    raise KeyError(f"no scorer for dataset '{dataset}'")


def zero_scores(dataset: str) -> dict:
    """Scores for a failed run (the method crashed): wrong on every measure."""
    keys = {"gpqa": ["parsed"], "game24": ["parsed"], "crosswords": ["letter_acc", "word_acc", "solved", "parsed"]}
    keys.update({name: ["em", "f1"] for name in ("hotpotqa", "morehopqa", "hybridqa")})
    return {"score": 0.0, **{key: 0.0 for key in keys[dataset]}}
