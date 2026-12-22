"""Offline data checks only. No model, tokenizer or device is needed."""
from difflib import SequenceMatcher
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata
import unittest


SOURCE = Path(__file__).with_name('references15.json')
HAN = re.compile(r'[\u4e00-\u9fff]')


def units(text):
    # Ignore case, punctuation and width. Compare Chinese characters and English words.
    text = unicodedata.normalize('NFKC', text).casefold()
    return re.findall(r'[\u4e00-\u9fff]|[a-z]+|[0-9]+', text)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = json.loads(SOURCE.read_text(encoding='utf-8-sig'))

    def samples(self):
        for axis, classes in self.bank.items():
            for item in classes:
                for field in ('examples', 'check'):
                    for index, text in enumerate(item[field]):
                        yield axis, item['zh'], field, index, text

    def test_labels_and_splits(self):
        self.assertEqual(set(self.bank), {'tone', 'goal', 'gist'})
        for axis, classes in self.bank.items():
            self.assertTrue(8 <= len(classes) <= 12, axis)
            for language in ('zh', 'en'):
                labels = [r[language] for r in classes]
                self.assertEqual(len({tuple(units(v)) for v in labels}), len(labels))
                for v in labels:
                    self.assertTrue(1 <= len(v.strip()) <= 45)
                    self.assertEqual(bool(HAN.search(v)), language == 'zh')
            for item in classes:
                self.assertEqual(set(item), {'zh', 'en', 'examples', 'check'})
                self.assertEqual(len(item['examples']), 4)
                self.assertEqual(len(item['check']), 2)

    def test_balanced_languages_and_natural_lengths(self):
        for axis, label, field, i, text in self.samples():
            with self.subTest(axis=axis, label=label, split=field, index=i):
                chinese = i < (2 if field == 'examples' else 1)
                self.assertEqual(text.strip(), text)
                self.assertNotIn('<|', text)
                self.assertNotIn('\n', text)
                self.assertEqual(bool(HAN.search(text)), chinese)
                self.assertIn(text[-1], '。？！' if chinese else '.?!')
                self.assertTrue(8 <= len(units(text)) <= 42 if chinese
                                else 5 <= len(units(text)) <= 24)

    def test_global_uniqueness(self):
        seen = {}
        for *_, text in self.samples():
            key = tuple(units(text))
            self.assertNotIn(key, seen, (seen.get(key), text))
            seen[key] = text

    def test_no_near_copy_in_holdouts(self):
        # Surface overlap alone cannot prove semantic independence.
        rows = [(field, text, units(text)) for _, _, field, _, text in self.samples()]
        for (a, left, x), (b, right, y) in combinations(rows, 2):
            if a == b == 'examples' or bool(HAN.search(left)) != bool(HAN.search(right)):
                continue
            sim = SequenceMatcher(None, x, y, autojunk=False)
            self.assertLess(sim.ratio(), .70, (left, right))
            self.assertLess(sim.find_longest_match().size,
                            8 if HAN.search(left) else 6, (left, right))


if __name__ == '__main__':
    unittest.main()
