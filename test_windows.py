import sys
import unittest

from project import CONFIG, DATA, SOURCE, STORE
from windows_ocr import spans, top_pages, windows


class TestWindows(unittest.TestCase):
    def test_boundaries(self):
        for n in [0, 1, 447, 448, 449, 832, 833, 3420]:
            ranges = list(spans(n, 448, 64))
            self.assertEqual((ranges[0][0], ranges[-1][1]), (0, n))
            for (_, end), (start, next_end) in zip(ranges, ranges[1:]):
                self.assertEqual(end-start, 64)
                self.assertGreater(next_end, end)
            self.assertTrue(all(end-start <= 448 for start, end in ranges))

    def test_max_and_ties(self):
        self.assertEqual(top_pages([3, 2, 1, 2], [.1, .2, .4, .4]), [1, 2, 3])

    def test_corpus(self):
        from transformers import AutoTokenizer
        sys.path.insert(0, str(SOURCE))
        from challenge import read_jsonl
        t = AutoTokenizer.from_pretrained(STORE / "BAAI")
        cfg = CONFIG["experiments"]["chunks"]
        total = 0
        for p in read_jsonl(DATA / "pages.jsonl"):
            parts = list(windows([p], t, cfg))
            total += len(parts)
            ids = parts[0].ids + [i for w in parts[1:] for i in w.ids[64:]]
            source = t(p["ocr_text"], verbose=False)
            self.assertEqual([t.cls_token_id, *ids, t.sep_token_id], source["input_ids"])
            self.assertTrue(all(w.text in p["ocr_text"] for w in parts))
        self.assertEqual(total, 1946)


if __name__ == "__main__":
    unittest.main()
