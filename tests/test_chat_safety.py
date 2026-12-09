import unittest

from chat_safety import escape_chat_text


class EscapeChatTextTests(unittest.TestCase):
    def test_escapes_script_markup(self):
        self.assertEqual(
            escape_chat_text('<script>alert("x")</script>'),
            '&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;',
        )

    def test_escapes_quotes_ampersands_and_attributes(self):
        self.assertEqual(
            escape_chat_text('" onmouseover="alert(1)" &'),
            '&quot; onmouseover=&quot;alert(1)&quot; &amp;',
        )

    def test_preserves_unicode_and_plain_text(self):
        self.assertEqual(escape_chat_text('Hello, नमस्ते 世界'), 'Hello, नमस्ते 世界')

    def test_escapes_model_generated_html_too(self):
        self.assertEqual(
            escape_chat_text('<img src=x onerror=alert(1)>'),
            '&lt;img src=x onerror=alert(1)&gt;',
        )


if __name__ == '__main__':
    unittest.main()
