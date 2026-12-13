import unittest
from unittest.mock import Mock

from scripts.seo_context import compact


class ContextTest(unittest.TestCase):
    def test_preserves_evidence_and_code(self):
        body = "Detailed example prose for a landing page. " * 12
        for suffix in [" https://example.com", " 403", " TO CONFIRM", " not checked", " `robots`"]:
            text = body + suffix
            self.assertEqual(compact(text, self.fail, 0.55), text)
        text = "# Review\n~~~text\n" + body + "\n~~~\n| key | value |\n"
        self.assertEqual(compact(text, self.fail, 0.55), text)

    def test_long_prose_and_no_expansion(self):
        engine = Mock()
        engine.oai_tokenizer.encode_ordinary.side_effect = list
        text = "Detailed example prose for a landing page. " * 12
        for result, expected in [("brief", "brief "), ("", text), (text * 2, text)]:
            engine.compress_prompt.return_value = {"compressed_prompt": result}
            self.assertEqual(compact(text, lambda: engine, 0.55), expected)
