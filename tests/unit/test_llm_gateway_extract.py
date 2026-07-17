"""Unit tests for LLMGateway.extract_content and shared util edge cases."""

import unittest
from types import SimpleNamespace

from app.services.llm.llm_gateway import LLMGateway, LLMResponseFormatError
from app.utils.env_utils import read_bool_env
from app.utils.text_utils import truncate_text, uniq_str_list


class ExtractContentTests(unittest.TestCase):
    def test_openai_style_dict(self):
        response = {"choices": [{"message": {"content": "hello"}}]}
        self.assertEqual(LLMGateway.extract_content(response), "hello")

    def test_dict_with_text_choice(self):
        response = {"choices": [{"text": "raw text"}]}
        self.assertEqual(LLMGateway.extract_content(response), "raw text")

    def test_dict_with_top_level_content(self):
        self.assertEqual(LLMGateway.extract_content({"content": "top"}), "top")

    def test_object_with_message_content(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="obj content"))]
        )
        self.assertEqual(LLMGateway.extract_content(response), "obj content")

    def test_multipart_content_list(self):
        response = {
            "choices": [
                {"message": {"content": [{"type": "text", "text": "part1 "}, {"text": "part2"}]}}
            ]
        }
        self.assertEqual(LLMGateway.extract_content(response), "part1 part2")

    def test_unsupported_format_raises(self):
        with self.assertRaises(LLMResponseFormatError):
            LLMGateway.extract_content(12345)

    def test_generic_object_content_attr(self):
        self.assertEqual(
            LLMGateway.extract_content(SimpleNamespace(content="generic")), "generic"
        )


class SharedUtilEdgeCaseTests(unittest.TestCase):
    def test_truncate_text_tiny_limits(self):
        self.assertEqual(truncate_text("abcdef", 2), "ab")
        self.assertEqual(truncate_text("abcdef", 3), "abc")
        self.assertTrue(truncate_text("abcdef", 5).endswith("..."))

    def test_read_bool_env_truthy_set(self, name="UNIT_TEST_BOOL_ENV"):
        import os

        for raw, expected in [("1", True), ("y", True), ("on", True), ("0", False), ("", False)]:
            os.environ[name] = raw
            try:
                self.assertEqual(read_bool_env(name, default=False), expected, raw)
            finally:
                os.environ.pop(name, None)

    def test_uniq_str_list_preserves_order(self):
        self.assertEqual(uniq_str_list(["b", "a", "b", "", None, "a"]), ["b", "a"])


class DedupHelperTests(unittest.TestCase):
    def test_parse_positive_int(self):
        from app.utils.text_utils import parse_positive_int

        self.assertEqual(parse_positive_int("42"), 42)
        self.assertIsNone(parse_positive_int("0"))
        self.assertIsNone(parse_positive_int("-3"))
        self.assertIsNone(parse_positive_int("abc"))
        self.assertIsNone(parse_positive_int(None))

    def test_read_tristate_bool_env(self):
        import os

        from app.utils.env_utils import read_tristate_bool_env

        name = "UNIT_TEST_TRISTATE_ENV"
        cases = [("1", True), ("off", False), ("garbage", True), ("", True)]
        for raw, expected in cases:
            os.environ[name] = raw
            try:
                self.assertEqual(read_tristate_bool_env(name, default=True), expected, raw)
            finally:
                os.environ.pop(name, None)
        self.assertFalse(read_tristate_bool_env(name, default=False))


if __name__ == "__main__":
    unittest.main()
