import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent.permissions import TOOL_NAMES, ToolPermissionError, execute_enabled_tool
from agent.tools import ToolContext, build_tools
from rag.answer import AnswerResult
from rag.retrieval import Source


def source(
    source_id: str = "S1",
    book_id: str = "book-a",
    title: str = "Operating Systems",
    section: str = "Chapter 4 > Deadlocks",
) -> Source:
    return Source(
        source_id,
        book_id,
        title,
        40,
        41,
        section,
        "A deadlock is a state in which processes wait indefinitely.",
        0.1,
        "text",
    )


def context(enabled: set[str] | None = None) -> ToolContext:
    return ToolContext(
        enabled_tools=frozenset(TOOL_NAMES if enabled is None else enabled),
        selected_book_ids=["book-a", "book-b"],
        catalog={
            "book-a": {"title": "Operating Systems"},
            "book-b": {"title": "Distributed Systems"},
        },
        history=[],
    )


class AgentToolTests(unittest.TestCase):
    def test_only_enabled_tools_are_registered_and_backend_rejects_disabled(self):
        state = context({"textbook_search"})
        tools = build_tools(state)
        self.assertEqual(set(tools), {"textbook_search"})
        with self.assertRaises(ToolPermissionError):
            execute_enabled_tool(
                "quiz_generator",
                {"topic": "deadlocks"},
                tools,
                state.enabled_tools,
            )

    def test_all_six_tool_schemas_are_registered_when_enabled(self):
        tools = build_tools(context())
        self.assertEqual(set(tools), set(TOOL_NAMES))
        self.assertIn("query", tools["textbook_search"].args)
        self.assertIn("book_titles", tools["multi_book_search"].args)
        self.assertIn("topic", tools["topic_summary"].args)
        self.assertIn("question_count", tools["quiz_generator"].args)

    @patch("agent.tools.retrieval.retrieve")
    def test_textbook_search_reuses_retrieval_and_keeps_source_metadata(self, retrieve):
        src = source()
        retrieve.return_value = ([src], [src])
        state = context({"textbook_search"})

        result = build_tools(state)["textbook_search"].invoke(
            {"query": "What is a deadlock?"}
        )

        self.assertIn("[S1] Operating Systems | pp. 40–41", result)
        self.assertIn("Chapter 4 > Deadlocks", result)
        self.assertEqual(state.sources, [src])
        self.assertEqual(state.retrieval_calls, 1)

    @patch("agent.tools.retrieval.retrieve")
    def test_multi_book_search_filters_only_selected_titles_and_groups_sources(self, retrieve):
        first, second = source(book_id="book-a"), source(
            "S2", "book-b", "Distributed Systems"
        )
        retrieve.return_value = ([first, second], [first, second])
        state = context({"multi_book_search"})

        result = build_tools(state)["multi_book_search"].invoke(
            {
                "query": "Compare deadlocks",
                "book_titles": ["Operating Systems", "Distributed Systems"],
            }
        )

        self.assertEqual(
            retrieve.call_args.args[1],
            ["book-a", "book-b"],
        )
        self.assertIn("## Operating Systems", result)
        self.assertIn("## Distributed Systems", result)

    @patch("agent.tools.ChatGroq")
    def test_query_rewriter_uses_model_only_when_invoked(self, chat_groq):
        chat_groq.return_value.invoke.return_value = SimpleNamespace(
            content="Types of CPU scheduling algorithms"
        )
        state = context({"query_rewriter"})
        state.history = [{"role": "user", "content": "Explain CPU scheduling."}]

        result = build_tools(state)["query_rewriter"].invoke(
            {"question": "What are its types?"}
        )

        self.assertEqual(result, "Types of CPU scheduling algorithms")
        self.assertEqual(state.llm_calls, 1)
        chat_groq.assert_called_once()
        self.assertIn(
            "Rewritten query: Types of CPU scheduling algorithms",
            [event["description"] for event in state.activity],
        )

    @patch("agent.tools.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_topic_summary_retrieves_passages_for_topic(
        self,
        retrieve,
        generate,
    ):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = AnswerResult("Summary [S1]", [src], False)
        state = context({"topic_summary"})

        result = build_tools(state)["topic_summary"].invoke(
            {"topic": "deadlocks", "book_title": "Operating Systems"}
        )

        self.assertEqual(result, "Summary [S1]")
        self.assertEqual(retrieve.call_args.args[0], "Summarize the textbook topic deadlocks")
        self.assertIsNone(retrieve.call_args.kwargs["section_filter"])
        self.assertEqual(state.final_sources, [src])

    @patch("agent.tools.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_topic_summary_summarizes_retrieved_passages(
        self,
        retrieve,
        generate,
    ):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = AnswerResult("Summary [S1]", [src], False)
        state = context({"topic_summary"})

        result = build_tools(state)["topic_summary"].invoke(
            {"topic": "Linear Regression"}
        )

        self.assertEqual(result, "Summary [S1]")
        self.assertEqual(
            retrieve.call_args.args[0],
            "Summarize the textbook topic Linear Regression",
        )
        self.assertIsNone(retrieve.call_args.kwargs["section_filter"])
        self.assertIn(
            "passages about the topic 'Linear Regression'",
            generate.call_args.args[0],
        )
        self.assertIn("only the retrieved textbook passages", generate.call_args.args[0])
        self.assertIn("Keep the answer brief", generate.call_args.args[0])

    @patch("agent.tools.generate_structured_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_source_verification_accepts_only_current_source_ids(
        self,
        retrieve,
        generate,
    ):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = {
            "status": "Supported",
            "explanation": "The passage defines this condition.",
            "citations": ["S1"],
        }
        state = context({"source_verification"})

        result = build_tools(state)["source_verification"].invoke(
            {"claim": "A deadlock can cause indefinite waiting."}
        )

        self.assertIn("**Supported**", result)
        self.assertIn("Operating Systems, pp. 40–41", result)
        self.assertEqual(state.final_sources, [src])

    @patch("agent.tools.generate_structured_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_source_verification_rejects_invented_citations(self, retrieve, generate):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = {
            "status": "Supported",
            "explanation": "Claim supported.",
            "citations": ["S99"],
        }
        state = context({"source_verification"})

        result = build_tools(state)["source_verification"].invoke(
            {"claim": "A deadlock can cause indefinite waiting."}
        )

        self.assertIn("invalid citations", result)
        self.assertTrue(state.refused)
        self.assertEqual(state.final_sources, [])

    @patch("agent.tools.generate_structured_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_quiz_generator_validates_count_and_citations(self, retrieve, generate):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = {
            "questions": [
                {
                    "type": "multiple_choice",
                    "question": "What does a deadlock involve?",
                    "choices": ["Indefinite waiting", "Page rendering"],
                    "answer": "Indefinite waiting",
                    "explanation": "The passage describes processes waiting indefinitely.",
                    "citations": ["S1"],
                }
            ]
        }
        state = context({"quiz_generator"})

        result = build_tools(state)["quiz_generator"].invoke(
            {
                "topic": "deadlocks",
                "difficulty": "Easy",
                "question_count": 1,
                "question_type": "multiple_choice",
            }
        )

        self.assertIn("What does a deadlock involve?", result)
        self.assertIn("Operating Systems, pp. 40–41", result)
        self.assertEqual(state.final_sources, [src])

    @patch("agent.tools.generate_structured_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_quiz_generator_rejects_invented_source_ids(self, retrieve, generate):
        retrieve.return_value = ([source()], [source()])
        generate.return_value = {
            "questions": [
                {
                    "type": "short_answer",
                    "question": "Define a deadlock.",
                    "answer": "Indefinite waiting",
                    "explanation": "Textbook explanation.",
                    "citations": ["S9"],
                }
            ]
        }
        state = context({"quiz_generator"})

        result = build_tools(state)["quiz_generator"].invoke(
            {
                "topic": "deadlocks",
                "question_count": 1,
                "question_type": "short_answer",
            }
        )

        self.assertIn("quiz citations", result)
        self.assertTrue(state.refused)


if __name__ == "__main__":
    unittest.main()
