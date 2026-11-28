from experiments.evaluation.scorers import extract_choice, score, score_crosswords, score_game24, token_f1

GOLD_GRID = "AGENDMOTORARTSYSALLESLEER"


def test_gpqa_letter_parsing():
    assert extract_choice("B") == "B"
    assert extract_choice("(c) 10^-4 eV") == "C"
    assert extract_choice("The answer is D") == "D"
    assert score("gpqa", "(B)", "B")["score"] == 1.0
    assert score("gpqa", "nothing", "B")["score"] == 0.0


def test_short_answer_normalisation():
    assert score("hotpotqa", "The Eiffel Tower.", "eiffel tower")["score"] == 1.0
    assert score("morehopqa", "four", "4")["score"] == 1.0
    assert score("hybridqa", "1,000", "1000")["score"] == 1.0
    assert token_f1("yes they are", "yes") == 0.0          # HotpotQA rule for yes/no
    assert 0 < token_f1("Martha Jane Coolidge", "Martha Coolidge") < 1


def test_game24_validator():
    assert score_game24("(10 - 4) * (5 - 1)", [1, 4, 5, 10])["score"] == 1.0
    assert score_game24("(10 - 4) * (5 - 1) = 24", [1, 4, 5, 10])["score"] == 1.0
    assert score_game24("(10 − 4) × (5 − 1)", [1, 4, 5, 10])["score"] == 1.0
    assert score_game24("4 * 6", [4, 6, 1, 1])["score"] == 0.0               # numbers not all used
    assert score_game24("(10 - 4) * (5 - 1)", [1, 4, 5, 9])["score"] == 0.0  # wrong numbers
    assert score_game24("8 / (3 - 8 / 3)", [3, 3, 8, 8])["score"] == 1.0    # needs exact fractions
    assert score_game24("__import__('os')", [1, 2, 3, 4])["parsed"] == 0.0


def test_crosswords_scoring():
    perfect = score_crosswords("AGEND MOTOR ARTSY SALLE SLEER", GOLD_GRID)
    assert perfect == {"score": 1.0, "letter_acc": 1.0, "word_acc": 1.0, "solved": 1.0, "parsed": 1.0}
    one_letter_wrong = score_crosswords("XGEND MOTOR ARTSY SALLE SLEER", GOLD_GRID)
    assert one_letter_wrong["letter_acc"] == 24 / 25
    assert one_letter_wrong["word_acc"] == 8 / 10                            # row 1 and column 1 are wrong
    assert score_crosswords("no grid here", GOLD_GRID)["parsed"] == 0.0
