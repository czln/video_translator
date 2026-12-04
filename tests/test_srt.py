from pathlib import Path
import tempfile
import unittest

from video_translator.srt import _format_timestamp, write_srt


class SrtTests(unittest.TestCase):
    def test_format_timestamp_clamps_negative_and_none(self):
        self.assertEqual(_format_timestamp(-0.5), "00:00:00,000")
        self.assertEqual(_format_timestamp(None), "00:00:00,000")
        self.assertEqual(_format_timestamp(3661.25), "01:01:01,250")

    def test_write_srt_sanitizes_blank_lines_and_handles_missing_values(self):
        segments = [
            {"start": -1.0, "end": 1.5, "text": "Line 1\r\n\r\nLine 2\n  \nLine 3"},
            {"start": None, "end": 2.0, "text": None},
        ]
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "nested" / "sub.srt"
            write_srt(segments, out)
            content = out.read_text(encoding="utf-8")

        expected = (
            "1\n"
            "00:00:00,000 --> 00:00:01,500\n"
            "Line 1\nLine 2\nLine 3\n\n"
            "2\n"
            "00:00:00,000 --> 00:00:02,000\n"
            "\n\n"
        )
        self.assertEqual(content, expected)

    def test_write_srt_uses_translated_text_when_requested(self):
        segments = [{"start": 0.0, "end": 1.0, "text": "hello", "translated_text": "bonjour\n\nmonde"}]
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "translated.srt"
            write_srt(segments, out, use_translated=True)
            content = out.read_text(encoding="utf-8")

        self.assertIn("bonjour\nmonde\n\n", content)
        self.assertNotIn("hello", content)


if __name__ == "__main__":
    unittest.main()
