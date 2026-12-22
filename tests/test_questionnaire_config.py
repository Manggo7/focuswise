"""Pemeriksaan sederhana struktur kuesioner FocusWise (tanpa dependensi pytest)."""
import unittest

from config import (
    CONTEXT_QUESTIONS,
    CONTEXT_QUESTIONS_BY_FEATURE,
    FEATURES,
    FREQUENCY_OPTIONS,
    TOTAL_SURVEY_QUESTIONS,
)


class QuestionnaireConfigTest(unittest.TestCase):
    def test_question_count(self):
        self.assertEqual(len(FEATURES), 4)
        self.assertEqual(len(CONTEXT_QUESTIONS), 8)
        self.assertEqual(TOTAL_SURVEY_QUESTIONS, 12)

    def test_all_context_questions_assigned_once(self):
        grouped = [key for keys in CONTEXT_QUESTIONS_BY_FEATURE.values() for key in keys]
        self.assertEqual(len(grouped), 8)
        self.assertEqual(set(grouped), set(CONTEXT_QUESTIONS))
        self.assertEqual(len(grouped), len(set(grouped)))

    def test_response_scales_are_zero_to_four(self):
        self.assertEqual([value for _, value in FREQUENCY_OPTIONS], [0, 1, 2, 3, 4])
        for feature in FEATURES.values():
            self.assertEqual(sorted({value for _, value in feature["options"]}), [0, 1, 2, 3, 4])

    def test_all_context_questions_have_help_and_recommendation(self):
        for question in CONTEXT_QUESTIONS.values():
            self.assertTrue(question["question"].strip())
            self.assertTrue(question["help"].strip())
            self.assertTrue(question["tip"].strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
