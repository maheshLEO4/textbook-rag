import unittest

from rag.conversation import retrieval_query
from rag.retrieval import _where


class RetrievalFilterTests(unittest.TestCase):
    def test_section_filter_is_applied_in_addition_to_selected_books(self):
        self.assertEqual(
            _where(["book-a", "book-b"], "Chapter 4 > Deadlocks"),
            {
                "$and": [
                    {"book_id": {"$in": ["book-a", "book-b"]}},
                    {"section": "Chapter 4 > Deadlocks"},
                ]
            },
        )

    def test_one_book_filter_remains_compatible_without_section_filter(self):
        self.assertEqual(_where(["book-a"]), {"book_id": "book-a"})

    def test_new_topic_does_not_mix_prior_conversation_into_search(self):
        question = "Explain about kernels."
        history = [
            {"role": "user", "content": "Explain logistic regression."},
            {"role": "assistant", "content": "A summary of logistic regression."},
        ]

        self.assertEqual(retrieval_query(question, history), question)

    def test_follow_up_references_keep_conversation_context(self):
        history = [{"role": "user", "content": "Explain CPU scheduling."}]

        self.assertIn(
            "Explain CPU scheduling.",
            retrieval_query("What are its types?", history),
        )


if __name__ == "__main__":
    unittest.main()
