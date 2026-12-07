import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

import agent.graph as graph_module
import agent.tools as tools_module
from rag.answer import AnswerResult
from rag.retrieval import Source


def source() -> Source:
    return Source(
        "S1",
        "book-a",
        "Operating Systems",
        10,
        10,
        "Chapter 1 > Processes",
        "A process is a program in execution.",
        0.1,
        "text",
    )


class AgentGraphTests(unittest.TestCase):
    @patch("agent.graph.ChatGroq")
    @patch("agent.graph.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_capabilities_question_is_answered_without_tools_or_books(
        self,
        retrieve,
        generate,
        chat_groq,
    ):
        chat_groq.return_value.invoke.return_value = AIMessage(
            content="I can help with textbook study."
        )
        result = graph_module.run_agent(
            "What can you do?",
            [],
            {},
            [
                {
                    "role": "assistant",
                    "content": "A process is a program in execution. [S2]",
                }
            ],
            set(),
        )

        self.assertIn("textbook study", result.answer)
        self.assertFalse(result.refused)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.retrieval_calls, 0)
        self.assertEqual(result.llm_calls, 1)
        retrieve.assert_not_called()
        generate.assert_not_called()
        chat_groq.return_value.bind_tools.assert_not_called()
        messages = chat_groq.return_value.invoke.call_args.args[0]
        self.assertEqual(len(messages), 2)
        self.assertIn("Respond EXACTLY with:", messages[0].content)
        self.assertNotIn("[S2]", str(messages))

    @patch("agent.graph.ChatGroq")
    @patch("agent.graph.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_textbook_question_uses_search_then_grounded_answer(
        self,
        retrieve,
        generate,
        chat_groq,
    ):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = AnswerResult("A process is a program in execution. [S1]", [src], False)
        chat_groq.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "textbook_search",
                    "args": {"query": "What is a process?"},
                    "id": "tool-call-1",
                    "type": "tool_call",
                }
            ],
        )

        result = graph_module.run_agent(
            "What is a process?",
            ["book-a"],
            {"book-a": {"title": "Operating Systems"}},
            [],
            {"textbook_search"},
        )

        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.retrieval_calls, 1)
        self.assertEqual(result.sources, [src])
        generate.assert_called_once()

    @patch("agent.graph.ChatGroq")
    @patch("agent.tools.retrieval.retrieve")
    def test_model_can_answer_casual_chat_without_using_available_search(
        self,
        retrieve,
        chat_groq,
    ):
        chat_groq.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
            content="Here's a lighthearted joke."
        )

        result = graph_module.run_agent(
            "Tell me a joke.",
            ["book-a"],
            {"book-a": {"title": "Operating Systems"}},
            [],
            {"textbook_search"},
        )

        self.assertEqual(result.answer, "Here's a lighthearted joke.")
        self.assertFalse(result.refused)
        self.assertEqual(result.retrieval_calls, 0)
        self.assertEqual(result.tool_calls, 0)
        retrieve.assert_not_called()

    @patch("agent.tools.retrieval.retrieve")
    def test_disabled_required_tool_blocks_without_retrieval(self, retrieve):
        result = graph_module.run_agent(
            "What is a process?",
            ["book-a"],
            {},
            [],
            {"quiz_generator"},
        )

        self.assertTrue(result.refused)
        self.assertIn("Textbook Search is disabled", result.answer)
        retrieve.assert_not_called()
        self.assertEqual(result.llm_calls, 0)

    @patch("agent.tools.ChatGroq")
    @patch("agent.graph.ChatGroq")
    @patch("agent.graph.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_query_rewriter_is_skipped_when_initial_retrieval_succeeds(
        self,
        retrieve,
        generate,
        selector_chat_groq,
        rewrite_chat_groq,
    ):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = AnswerResult("A process is a program in execution. [S1]", [src], False)
        selector_chat_groq.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "textbook_search",
                    "args": {"query": "What is a process?"},
                    "id": "tool-call-1",
                    "type": "tool_call",
                }
            ],
        )

        result = graph_module.run_agent(
            "What is a process?",
            ["book-a"],
            {"book-a": {"title": "Operating Systems"}},
            [{"role": "user", "content": "Earlier question"}],
            {"textbook_search", "query_rewriter"},
        )

        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.retrieval_calls, 1)
        rewrite_chat_groq.assert_not_called()

    @patch("agent.tools.ChatGroq")
    @patch("agent.graph.ChatGroq")
    @patch("agent.graph.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    def test_query_rewriter_retries_once_when_evidence_is_insufficient(
        self,
        retrieve,
        generate,
        selector_chat_groq,
        rewrite_chat_groq,
    ):
        src = source()
        retrieve.side_effect = [([], []), ([src], [src])]
        generate.return_value = AnswerResult("A process is a program in execution. [S1]", [src], False)
        selector_chat_groq.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "textbook_search",
                    "args": {"query": "What is it?"},
                    "id": "tool-call-1",
                    "type": "tool_call",
                }
            ],
        )
        rewrite_chat_groq.return_value.invoke.return_value = AIMessage(
            content="Definition of a process"
        )

        result = graph_module.run_agent(
            "What is it?",
            ["book-a"],
            {"book-a": {"title": "Operating Systems"}},
            [{"role": "user", "content": "Explain processes."}],
            {"textbook_search", "query_rewriter"},
        )

        self.assertEqual(result.retrieval_calls, 2)
        self.assertEqual(result.llm_calls, 3)
        self.assertEqual(retrieve.call_args.args[0], "Definition of a process")

    @patch("agent.tools.generate_answer")
    @patch("agent.tools.retrieval.retrieve")
    @patch("agent.graph.ChatGroq")
    def test_enabled_special_tool_is_bound_and_executed_by_langgraph(
        self,
        chat_groq,
        retrieve,
        generate,
    ):
        src = source()
        retrieve.return_value = ([src], [src])
        generate.return_value = AnswerResult("Summary [S1]", [src], False)
        call = {
            "name": "topic_summary",
            "args": {"topic": "Processes", "book_title": "Operating Systems"},
            "id": "tool-call-1",
            "type": "tool_call",
        }
        chat_groq.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
            content="",
            tool_calls=[call],
        )

        result = graph_module.run_agent(
            "Summarize processes",
            ["book-a"],
            {"book-a": {"title": "Operating Systems"}},
            [],
            {"topic_summary", "textbook_search", "quiz_generator"},
        )

        self.assertEqual(result.answer, "Summary [S1]")
        self.assertEqual(result.retrieval_calls, 1)
        self.assertEqual(result.llm_calls, 2)
        exposed_tools = chat_groq.return_value.bind_tools.call_args.args[0]
        self.assertEqual([tool.name for tool in exposed_tools], ["topic_summary"])


if __name__ == "__main__":
    unittest.main()
