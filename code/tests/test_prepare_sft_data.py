"""Tests for scripts/prepare_sft_data.py: the LaTeX conversion, the exact arithmetic check, answer text, the response
format under our own reward function, the contamination rules, and an end-to-end run on a tiny synthetic dataset
with one planted case for every question filter.

Needs pyarrow and tokenizers (no GPU; the end-to-end run switches the embedding check off).
Run from MyModel/code:  python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import prepare_sft_data as sft  # noqa: E402
from rl.rewards import format_ok, score_response  # noqa: E402


def check(solution: str, gold: Fraction):
    """check_solution without the 200-character minimum, so each rule can be tested on a short example."""
    return sft.check_solution(solution, gold, min_chars=0)


class TestText(unittest.TestCase):
    def test_boxed_is_replaced_in_place(self):
        self.assertEqual(sft.replace_boxed("So, Emily ate \\boxed{7} cookies."), ("So, Emily ate 7 cookies.", ["7"]))
        self.assertEqual(sft.replace_boxed("x \\boxed{\\frac{1}{2}} y"), ("x \\frac{1}{2} y", ["\\frac{1}{2}"]))
        self.assertIsNone(sft.replace_boxed("broken \\boxed{12"))

    def test_light_latex_becomes_plain_text(self):
        self.assertEqual(sft.to_plain("which is $120 \\times \\frac{1}{3} = 40$ chicks"),
                         "which is 120 * (1/3) = 40 chicks")
        self.assertEqual(sft.to_plain("$20 * 10 = 200$ miles, \\$5 each, 20\\% off"),
                         "20 * 10 = 200 miles, $5 each, 20% off")
        self.assertEqual(sft.to_plain("$5 \\text{ miles} \\cdot 2$ and $3^{2}$"), "5 miles * 2 and 3^2")

    def test_other_latex_is_rejected(self):
        self.assertIsNone(sft.to_plain("$\\sqrt{16} = 4$"))
        self.assertIsNone(sft.to_plain("$1 + 2 + \\cdots$"))   # \cdots is not \cdot

    def test_mixed_numbers_are_rejected(self):
        # Build 3 turned "9\frac{1}{3}" (9 1/3) into "9(1/3)", which reads as 9 * 1/3 (label check, Q44).
        self.assertIsNone(sft.to_plain("One-third of 28 is $28 / 3 = 9\\frac{1}{3}$ years."))
        self.assertEqual(sft.to_plain("$120 \\times \\frac{1}{3} = 40$"), "120 * (1/3) = 40")

    def test_currency_dollar_signs_stay(self):
        # Build 1 rejected these (an odd number of $); the teacher writes money as a lone $ beside $...$ math.
        self.assertEqual(sft.to_plain("The haircut is $45.\nA 25% tip is $45 * 25 / 100 = 11.25$."),
                         "The haircut is $45.\nA 25% tip is 45 * 25 / 100 = 11.25.")
        self.assertEqual(sft.to_plain("each pair costs $6. So the total is $4 * 6 = 24$."),
                         "each pair costs $6. So the total is 4 * 6 = 24.")
        self.assertEqual(sft.to_plain("between $5 and $10 per hour"), "between $5 and $10 per hour")
        self.assertEqual(sft.to_plain("$\\$5 \\times 3 = \\$15$"), "$5 * 3 = $15")

    def test_rounding_language(self):
        for text in ("so we round this number to 26", "which is approximately 3.3", "rounded to the nearest cent",
                     "to the nearest whole number", "Since we can't have a fraction of a chick, ", "about 3 ≈ 3.1",
                     "she discards 18 nickels (as you cannot discard a fraction of a nickel)",
                     "which is 10 daisies (we can't throw away a fraction of a daisy)",
                     "Since number of vehicles is a whole number, we can round 9.6 to 10."):
            self.assertIsNotNone(sft._ROUNDING.search(text), text)
        for text in ("In the first round, she scored 5 points.", "In round 2 she scored 7 points.",
                     "a round trip of 20 miles", "all year round",
                     "Since the number of buses must be a whole number, we need 5 buses."):
            self.assertIsNone(sft._ROUNDING.search(text), text)


class TestArithmetic(unittest.TestCase):
    def test_parse_arithmetic(self):
        self.assertEqual(sft.parse_arithmetic("(1.5 * 2) + 12"), Fraction(15))
        self.assertEqual(sft.parse_arithmetic("6 / (1/2)"), Fraction(12))
        self.assertEqual(sft.parse_arithmetic("-3 + 5"), Fraction(2))
        self.assertEqual(sft.parse_arithmetic("1,200 * 2"), Fraction(2400))
        for bad in ("2 1/2", "3 +", "(2", "4 / 0", "2^3", "abc", ""):
            self.assertIsNone(sft.parse_arithmetic(bad), bad)

    def test_equations_true_rounded_and_wrong(self):
        self.assertEqual(sft.check_equations("so (1.5 * 2) + 12 = 3 + 12 = 15 miles"), (1, 0, 0))
        self.assertEqual(sft.check_equations("40 * (2/3) = 26.67 chicks"), (1, 1, 0))
        self.assertEqual(sft.check_equations("12 * 3 = 38 apples"), (1, 0, 1))
        self.assertEqual(sft.check_equations("$40 - $26 = $14 left"), (1, 0, 0))
        self.assertEqual(sft.check_equations("x = 12 / 3 = 4"), (1, 0, 0))
        self.assertEqual(sft.check_equations("2 x 3 = 6"), (1, 0, 0))
        self.assertEqual(sft.check_equations("5 + 3 = 8 and 8 * 2 = 17"), (2, 0, 1))

    def test_labels_and_coefficients_are_not_claims(self):
        # Both were false "wrong" flags in build 1's sample.
        self.assertEqual(sft.check_equations(
            "Number of attendees in 2021 - Number of attendees in 2022 = 2415 - 1550 = 865"), (1, 0, 0))
        self.assertEqual(sft.check_equations("we know that 15 = (1/3)x so x = 45"), (0, 0, 0))
        self.assertEqual(sft.check_equations("so 8 = 3 + 5"), (1, 0, 0))   # a true claim with the literal first

    def test_steps_that_hid_from_build_3(self):
        # Each line hid a rounded step from build 3's reader: from the blind label check (Q31, Q49, Q38) and from the
        # questions that kept a single passing solution. Build 4 must read every one of them as rounded.
        cases = ["880 minutes / 60 = 14.67 hours",
                 "$1000/month / 30 days/month = $33.33/day",
                 "25 / 3 = 8 (we can ignore the remainder since we're counting people)",
                 "1/3 of the remaining 100 eggs hatch successfully, i.e. 100 / 3 = 33.33.",
                 "2/3 of $160 is (2/3) x 160 = 106.67.",
                 "Third day's attendance = (2/3)x\n= (2/3)(739)\n= 493",
                 "The average is 264 flowers / 26 meadows = 10.15 flowers/meadow.",
                 "one-third of the remaining daisies (32 / 3 = 10.67) wilted"]
        for text in cases:
            self.assertEqual(sft.check_equations(text), (1, 1, 0), text)

    def test_build_4_false_flags_are_gone(self):
        # Build 4's sample of "equation false" rejections that were true: variables read as units, mixed units,
        # a label's words, a clock time, a comma in the leading label. None may be flagged false now.
        for text in ("Amount received by the speaker = 60% of 40,000 = 40,000 * 60 / 100 = $24,000",
                     "she will arrive at the station at 8:55 + 25 minutes = 9:20 a.m.",
                     "Subtracting 8 from both sides gives $x/2 = 32$.",
                     "Multiplying both sides by 3/2 we get $x = 80 * (3/2) = 80 * 1.5 = 120$.",
                     "Olivia sang for 4 hours + 30 minutes + 2 hours = 6.5 hours.",
                     "Therefore $3x + 6 = 24$ which implies $3x = 24 - 6 = 18$ and so $x = 18 / 3 = 6$.",
                     "- Insurance: 3/4 of student loan payment = 3/4 * 400.00 = 300.00",
                     "Multiplying both sides of the equation by 3 gives $x - 8 = 12$."):
            self.assertEqual(sft.check_equations(sft.to_plain(text) or text)[2], 0, text)

    def test_build_4_escapes_are_caught(self):
        for text in ("First, let's calculate 2/3 of 230. 2/3 * 230 = 153.33.",
                     "2/3 of the remaining 400 pounds of supplies, i.e., 400 * 2/3 = 266.67 pounds."):
            self.assertEqual(sft.check_equations(text), (1, 1, 0), text)

    def test_units_do_not_create_false_flags(self):
        for text in ("He had 8 apples - 5 = 3", "3 hours * 60 minutes = 180 minutes", "5 bags * 3 kg = 15 kg",
                     "60 km/h * 2 h = 120 km", "she has 5 apples and 3 pears = 8 fruits"):
            self.assertEqual(sft.check_equations(text)[1:], (0, 0), text)

    def test_coefficients_and_commas(self):
        # False "wrong" flags in build 2's sample, and a rounding misfiled as "wrong" because of the comma.
        self.assertEqual(sft.check_equations("9 * 15 = 3x"), (0, 0, 0))
        self.assertEqual(sft.check_equations("120 - 30 = 5x, so x = 18"), (0, 0, 0))
        self.assertEqual(sft.check_equations("3 * 5 = 15 miles"), (1, 0, 0))
        self.assertEqual(sft.check_equations("28,000 / 12 = 2,333.33"), (1, 1, 0))

    def test_text_that_is_not_an_arithmetic_run_is_not_checked(self):
        for text in ("20% of 50 = 10", "He had 8 apples - 5 = 3", "3 hours * 60 minutes = 180 minutes",
                     "the ratio 2:3 = 4:6", "so the answer is 7", "(which is 5 + 3 = 8)"):
            checked, rounded, wrong = sft.check_equations(text)
            self.assertEqual((rounded, wrong), (0, 0), text)


class TestSolutionsAndAnswers(unittest.TestCase):
    GOOD = ("Eva drives $20 * 10 = 200$ miles.\nThis leaves $240 - 200 = 40$ miles.\n"
            "Thus, Eva needs to drive \\boxed{40} miles.")

    def test_check_solution(self):
        think, reason = check(self.GOOD, Fraction(40))
        self.assertEqual(reason, "ok")
        self.assertEqual(think, "Eva drives 20 * 10 = 200 miles.\nThis leaves 240 - 200 = 40 miles.\n"
                                "Thus, Eva needs to drive 40 miles.")
        self.assertEqual(check(self.GOOD, Fraction(41))[1], "boxed_mismatch")
        self.assertEqual(check(self.GOOD.replace("= 40$", "= 41$"), Fraction(40))[1], "equation_wrong")
        emma = ("She took $40 \\times \\frac{2}{3} = 26.67$ chicks, so we round this number to 26.\n"
                "$40 - 26 = 14$, so \\boxed{14}.")
        self.assertEqual(check(emma, Fraction(14))[1], "rounding_language")
        self.assertEqual(check("Each gets $10 / 3 = 3.33$ pies: \\boxed{3.33}", Fraction("3.33"))[1],
                         "equation_rounded")
        self.assertEqual(check("Two answers \\boxed{1} and \\boxed{2}", Fraction(1))[1], "boxed_count")
        self.assertEqual(check("Uses $\\sqrt{16} = 4$ so \\boxed{4}", Fraction(4))[1], "latex")
        self.assertEqual(check("<answer>4</answer> \\boxed{4}", Fraction(4))[1], "tag_in_text")
        liam = "Liam's speed is $2/3 * 7.5 = 0.6666666666666666 * 7.5 = 5$ miles per hour: \\boxed{5}"
        self.assertEqual(check(liam, Fraction(5))[1], "float_artifact")
        # The teacher's own text was cut off (label check, Q44); a comma ending is unfinished too.
        self.assertEqual(check("So Rachel is 3 years younger.\nThus, Rachel is \\boxed{6} years ol", Fraction(6))[1],
                         "unfinished")
        self.assertEqual(check("She has $5 + 2 = 7$ apples: \\boxed{7},", Fraction(7))[1], "unfinished")

    def test_rounded_label(self):
        # Build 1 kept this one with the label 3.67: no equation and no rounding word, but 11/3 != 3.67.
        emily = ("On Saturday she read 3 + 2 = 5 hours.\nThe total is 3 + 3 + 5 = 11 hours over 3 days.\n"
                 "So on average she read 11/3 hours.\nThus, Emily spent \\boxed{3.67} hours reading on average.")
        self.assertEqual(check(emily, Fraction("3.67")), (None, "label_is_rounded"))
        exact = "Each of the 2 friends gets $29 / 2 = 14.5$ hours.\nSo each gets \\boxed{14.5} hours."
        self.assertEqual(check(exact, Fraction("14.5"))[1], "ok")
        self.assertFalse(sft.rounds_to_label("10 / 3 is not used; the answer is 3", Fraction(3)))
        # Division said in words (build 4's lone survivors), for labels with two or more decimals only.
        words = "Since this total is divided equally among 3 teams, we divide $1180 by 3 to get $393.33."
        self.assertTrue(sft.rounds_to_label(words, Fraction("393.33")))
        self.assertFalse(sft.rounds_to_label("She splits $9 among 4 friends: 9 / 4 = 2.25 each.", Fraction("2.25")))
        self.assertFalse(sft.rounds_to_label("He adds 7.5 and 5 to get 12.5.", Fraction("12.5")))


class TestAuthorsRules(unittest.TestCase):
    """The dataset authors' own SFT rules (NeMo-Skills, commit bcf059af55c2), reimplemented after an audit."""

    def test_trim_matches_the_authors_test_cases(self):
        # The four TrimSolutions test cases from NeMo-Skills' math_sft.yaml, then two edge cases of ours.
        cases = [("Solution ends at \\boxed{0}\nThis line is useless.", "Solution ends at \\boxed{0}"),
                 ("Solution continues \\boxed{7} after boxed", "Solution continues \\boxed{7} after boxed"),
                 ("Solution\n\ncontinues \n\n\\boxed{7} after\n boxed", "Solution\n\ncontinues \n\n\\boxed{7} after"),
                 ("Works alright with newlines inside \\boxed{7\n5} and properly\ncuts after",
                  "Works alright with newlines inside \\boxed{7\n5} and properly"),
                 ("no box here\nsecond line", "no box here\nsecond line"),
                 ("broken \\boxed{7\nmore", "broken \\boxed{7\nmore")]
        for given, expected in cases:
            self.assertEqual(sft.trim_after_answer_line(given), expected, given)

    def test_minimum_length_after_trimming(self):
        short = "Short: $2 + 2 = 4$ so \\boxed{4}."
        self.assertEqual(sft.check_solution(short, Fraction(4))[1], "too_short")
        self.assertEqual(sft.check_solution(short, Fraction(4), min_chars=0)[1], "ok")
        # The authors trim first, then measure: text after the answer line does not count towards the 200.
        self.assertEqual(sft.check_solution(short + "\n" + "x" * 300, Fraction(4))[1], "too_short")

    def test_answer_text(self):
        self.assertEqual(sft.answer_text(Fraction(14)), "14")
        self.assertEqual(sft.answer_text(Fraction(29, 2)), "14.5")
        self.assertEqual(sft.answer_text(Fraction(-7, 2)), "-3.5")
        self.assertEqual(sft.answer_text(Fraction(1, 3)), "1/3")
        self.assertEqual(sft.answer_text(Fraction("498.20")), "498.2")
        self.assertEqual(sft.answer_text(Fraction(1, 8)), "0.125")

    def test_every_response_scores_correct_under_our_reward(self):
        for value in (Fraction(14), Fraction(29, 2), Fraction(1, 3), Fraction(-7, 2), Fraction(100000)):
            response = sft.make_response("Some working.\n12 + 2 = 14", sft.answer_text(value))
            self.assertTrue(format_ok(response), response)
            score = score_response(response, value, num_tokens=20)
            self.assertTrue(score.correct and score.format_ok, response)


class TestContamination(unittest.TestCase):
    def test_masked_ngrams_catch_changed_numbers(self):
        test_q = "Sam had 9 dimes in his bank and his dad gave him 7 more dimes today"
        sft_q = "Sam had 12 dimes in his bank and his dad gave him 4 more dimes today"
        self.assertFalse(sft.plain_ngrams(sft_q) & sft.plain_ngrams(test_q))
        self.assertTrue(sft.masked_ngrams(sft_q) & sft.masked_ngrams(test_q))

    def test_embedding_rule(self):
        self.assertTrue(sft.embedding_drop(0.91, False, 0.90, 0.80))
        self.assertTrue(sft.embedding_drop(0.85, True, 0.90, 0.80))
        self.assertFalse(sft.embedding_drop(0.85, False, 0.90, 0.80))
        self.assertFalse(sft.embedding_drop(0.79, True, 0.90, 0.80))


TEST_Q = "Allan brought two balloons and Jake brought four balloons to the park today with his sister Mary"
MASK_TEST_Q = "Sam had 9 dimes in his bank and his dad gave him 7 more dimes today at noon"
RL_Q = "Tom has 3 red marbles and 5 blue marbles. How many marbles does Tom have?"
GOOD_Q = "Eva plans a 240-mile road trip. She drives 20 miles a day for 10 days. How far does she drive on day 11?"
GOOD_SHORT = "She drives $20 * 10 = 200$ miles, so $240 - 200 = 40$ are left: \\boxed{40}."
GOOD_LONG = ("Eva needs to drive a total of 240 miles.\nShe drives 20 miles a day for 10 days, which is "
             "$20 * 10 = 200$ miles.\nThis leaves $240 - 200 = 40$ miles.\nThus, Eva needs to drive \\boxed{40} miles.")
BAD_EQ = "She drives $20 * 10 = 210$ miles in ten days, and the rest is \\boxed{40}."
MONEY_Q = "A haircut costs $45 and Emily tips 25%. How much does Emily pay in total for her haircut?"
MONEY_SOL = ("The cost of the haircut is $45.\nA 25% tip amounts to $45 * 25 / 100 = 11.25$.\n"
             "So Emily pays $45 + 11.25 = 56.25$.\nThus Emily pays \\boxed{56.25} dollars.")


class TestEndToEnd(unittest.TestCase):
    def _inputs(self, tmp: Path):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer, models, pre_tokenizers

        rows = []

        def add(problem, solutions, answer, source="augmented_gsm8k"):
            rows.extend({"problem": problem, "generated_solution": s, "expected_answer": answer,
                         "problem_source": source} for s in solutions)

        add(GOOD_Q, [GOOD_LONG] * 14 + [BAD_EQ, GOOD_SHORT], "40")                    # kept: the short one
        add(MONEY_Q, [MONEY_SOL] * 16, "56.25")                                         # kept: currency $ stays
        add("Mia has 4 cats. How many cat legs are there in her house?", ["$4 * 4 = 16$ legs: \\boxed{16}"] * 5,
            "16")                                                                       # low votes
        add(f"Here is a story. {TEST_Q}. How many balloons were there?", ["$2 + 4 = 6$: \\boxed{6}"] * 16, "6")
        add("Sam had 12 dimes in his bank and his dad gave him 4 more dimes today at noon. How many now?",
            ["$12 + 4 = 16$: \\boxed{16}"] * 16, "16")                                  # masked 10-gram
        add(RL_Q, ["$3 + 5 = 8$: \\boxed{8}"] * 16, "8")                                # an RL question
        add("Lily picks 5 or 6 roses. How many roses does she pick?", ["\\boxed{5}"], "5")
        add("Lily picks 5 or 6 roses. How many roses does she pick?", ["\\boxed{6}"], "6")   # conflicting answers
        add("Ben shares 10 pies among 3 friends. How much pie does each friend get?",
            ["Each gets $10 / 3 = 3.33$ pies, approximately \\boxed{3.33}."] * 16, "3.33")   # no passing solution
        add("A GSM8K training question that is not augmented.", ["\\boxed{1}"] * 20, "1", source="gsm8k")
        (tmp / "in").mkdir()
        pq.write_table(pa.Table.from_pylist(rows), tmp / "in" / "train-00000-of-00001.parquet")

        (tmp / "cur").mkdir()
        item = lambda q, a, src, tier: json.dumps({"question": q, "answer": a, "numeric": True, "source": src,  # noqa
                                                    "tier": tier}) + "\n"
        (tmp / "cur" / "gsm8k_test.jsonl").write_text(item(TEST_Q, "6", "gsm8k", "eval_hard"))
        (tmp / "cur" / "mawps_test.jsonl").write_text(item(MASK_TEST_Q, "16", "mawps", "eval_easy"))
        (tmp / "cur" / "easy.jsonl").write_text(item(RL_Q, "8", "mawps", "easy"))

        tok = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok.save(str(tmp / "tokenizer.json"))

    def test_planted_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._inputs(tmp)
            # The planted solutions are deliberately short, so the 200-character minimum is switched off here.
            manifest = sft.prepare(tmp / "in", tmp / "cur", tmp / "tokenizer.json", tmp / "out", embed_model=None,
                                   min_solution_chars=0, log=lambda msg: None)
            self.assertEqual(manifest["parameters"]["min_solution_chars"], 0)
            kept = [json.loads(line) for name in ("train", "valid")
                    for line in (tmp / "out" / f"sft_{name}.jsonl").read_text().splitlines()]
            dropped = [json.loads(line) for line in (tmp / "out" / "dropped_questions.jsonl").read_text().splitlines()]
            self.assertTrue((tmp / "out" / "spot_check.json").exists())
            self.assertTrue((tmp / "out" / "audit_examples.json").exists())

        self.assertEqual(manifest["rows"], 16 + 16 + 5 + 16 + 16 + 16 + 2 + 16)   # the 20 gsm8k rows are not read
        self.assertEqual(manifest["questions"], 8)
        self.assertEqual(sorted(r["reason"] for r in dropped), sorted(
            ["low_votes", "conflicting_answers", "overlap_exact_or_10gram", "overlap_exact_or_10gram",
             "overlap_masked_10gram", "rounding_question"]))
        self.assertEqual(manifest["question_drops"], {"low_votes": 1, "conflicting_answers": 1,
                                                      "overlap_exact_or_10gram": 2, "overlap_masked_10gram": 1,
                                                      "rounding_question": 1})   # Ben's pies: 16 of 16 round
        self.assertEqual(manifest["overlap_exact_or_10gram_by_set"], {"gsm8k_test": 1, "rl_easy": 1})
        self.assertEqual(manifest["overlap_masked_10gram_by_set"], {"mawps_test": 1})
        self.assertEqual(manifest["solution_checks"]["equation_wrong"], 1)
        self.assertEqual(manifest["solution_checks"]["rounding_language"], 16)
        self.assertEqual(len(kept), 2)
        by_question = {ex["question"]: ex for ex in kept}
        ex = by_question[GOOD_Q]
        self.assertEqual(ex["response"], "<think>\nShe drives 20 * 10 = 200 miles, so 240 - 200 = 40 are left: 40."
                                         "\n</think>\n<answer>40</answer>")
        self.assertEqual((ex["answer"], ex["votes"], ex["passing_solutions"]), ("40", 16, 15))
        self.assertEqual(by_question[MONEY_Q]["response"],
                         "<think>\nThe cost of the haircut is $45.\nA 25% tip amounts to 45 * 25 / 100 = 11.25.\n"
                         "So Emily pays 45 + 11.25 = 56.25.\nThus Emily pays 56.25 dollars.\n</think>\n"
                         "<answer>56.25</answer>")


if __name__ == "__main__":
    unittest.main()
