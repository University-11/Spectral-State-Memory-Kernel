import tempfile
import unittest
from pathlib import Path

from spectral_state_memory.tinystories import ByteTokenizer, WordTokenizer, iter_stories, iter_tinystories_sequences


class TinyStoriesTest(unittest.TestCase):
    def test_reads_jsonl_and_generates_fixed_length_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stories.jsonl"
            path.write_text(
                '{"text": "Lily found a red shell."}\n'
                '{"text": "Tom made soup."}\n',
                encoding="utf-8",
            )

            tokenizer = WordTokenizer(lowercase=True)
            examples = list(
                iter_tinystories_sequences(
                    path,
                    tokenizer=tokenizer,
                    sequence_length=4,
                    stride=2,
                    update_vocab=True,
                    drop_short=False,
                )
            )

        self.assertGreater(tokenizer.vocab_size, 4)
        self.assertTrue(examples)
        self.assertTrue(all(len(example.input_ids) == 4 for example in examples))
        self.assertTrue(all(len(example.target_ids) == 4 for example in examples))
        self.assertEqual(examples[0].target_ids[:-1], examples[0].input_ids[1:])

    def test_reads_plain_text_stories_split_by_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stories.txt"
            path.write_text("One line.\nStill first.\n\nSecond story.\n", encoding="utf-8")
            stories = list(iter_stories(path))

        self.assertEqual(stories, ["One line. Still first.", "Second story."])

    def test_byte_tokenizer_works_with_sequence_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stories.txt"
            path.write_text("A tiny tale.", encoding="utf-8")
            tokenizer = ByteTokenizer()
            examples = list(
                iter_tinystories_sequences(
                    path,
                    tokenizer=tokenizer,
                    sequence_length=6,
                    stride=6,
                    update_vocab=False,
                )
            )

        self.assertEqual(tokenizer.vocab_size, 259)
        self.assertTrue(examples)
        self.assertEqual(len(examples[0].input_ids), 6)


if __name__ == "__main__":
    unittest.main()
