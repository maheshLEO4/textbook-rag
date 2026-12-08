import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from groq import BadRequestError

from rag import config
from rag.answer import _is_json_validation_error, _response_format, generate_answer
from rag.retrieval import Source


class GenerateAnswerTests(unittest.TestCase):
    def setUp(self):
        self.source = Source(
            id="S1",
            book_id="book-1",
            book_title="Textbook",
            page_start=1,
            page_end=1,
            section="",
            text="Relevant textbook information.",
            distance=0.1,
            method="dense",
        )

    @staticmethod
    def _response():
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"answerable": true, '
                            '"answer": "A supported answer [S1].", '
                            '"citations": ["S1"]}'
                        )
                    )
                )
            ]
        )

    @staticmethod
    def _bad_request_error(code):
        response = httpx.Response(
            400,
            json={"error": {"code": code}},
            request=httpx.Request(
                "POST",
                "https://api.groq.com/openai/v1/chat/completions",
            ),
        )
        return BadRequestError(
            "Bad request",
            response=response,
            body=response.json(),
        )

    def test_retries_json_validation_failure_without_response_format(self):
        error = self._bad_request_error("json_validate_failed")
        create = Mock(side_effect=[error, self._response()])
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create),
            )
        )
        groq = SimpleNamespace(Groq=Mock(return_value=client))

        with (
            patch.object(config, "GROQ_API_KEY", "test-key"),
            patch.dict(sys.modules, {"groq": groq}),
        ):
            result = generate_answer("Question", [self.source], history=[])

        self.assertEqual(result.answer, "A supported answer [S1].")
        self.assertFalse(result.refused)
        self.assertEqual(create.call_count, 2)
        self.assertEqual(
            create.call_args_list[0].kwargs["response_format"],
            _response_format(),
        )
        self.assertNotIn("response_format", create.call_args_list[1].kwargs)

    def test_only_json_validation_errors_are_retryable(self):
        error = self._bad_request_error("invalid_request")
        self.assertFalse(_is_json_validation_error(error))

    def test_uses_structured_citations_when_answer_has_no_inline_markers(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"answerable": true, '
                            '"answer": "A supported answer.", '
                            '"citations": ["S1"]}'
                        )
                    )
                )
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(return_value=response)),
            )
        )
        groq = SimpleNamespace(Groq=Mock(return_value=client))

        with (
            patch.object(config, "GROQ_API_KEY", "test-key"),
            patch.dict(sys.modules, {"groq": groq}),
        ):
            result = generate_answer("Question", [self.source], history=[])

        self.assertFalse(result.refused)
        self.assertEqual(result.answer, "A supported answer.\n\n[S1]")
        self.assertEqual(result.sources, [self.source])


if __name__ == "__main__":
    unittest.main()
