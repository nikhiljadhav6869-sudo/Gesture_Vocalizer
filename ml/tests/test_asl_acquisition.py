"""Guard development expansion against person and recording leakage."""

import unittest

from scripts.expand_asl_development import (
    DEST,
    select_additions,
    validate_development,
    validate_receipts,
)
from scripts.acquire_asl_public import KNOWN, WORDS


def metadata():
    result = {}
    for word in WORDS:
        names = [f"4a.1-{word}-{i}.mp4" for i in range(8)]
        names += [f"4a.2-{word}-{i}.mp4" for i in range(8)]
        result[word] = {"train": {"orig_name": dict(enumerate(reversed(names)))}}
    return result


def row(
    person="popsign:4a.1",
    split="train",
    digest="new",
    group="recording",
    identity="clip",
):
    return {
        "id": identity,
        "signer": person,
        "split": split,
        "sha256": digest,
        "recording_group": group,
    }


class ASLAcquisitionChecks(unittest.TestCase):
    def test_receipts_must_match_fixed_selection_and_location(self):
        item = {
            "filename": "4a.1-book-0.mp4",
            "word": "book",
            "signer": "4a.1",
            "archive": "source",
        }
        plan = {"clips": [item]}
        receipt = {**item, "video": str(DEST / "clips/train/book" / item["filename"])}
        validate_receipts([receipt], plan)
        for bad in (
            [],
            [receipt, receipt],
            [{**receipt, "signer": "4a.2"}],
            [{**receipt, "video": str(DEST / "elsewhere.mp4")}],
        ):
            with self.assertRaises(ValueError):
                validate_receipts(bad, plan)

    def test_selection_is_fixed_and_excludes_used_and_other_people(self):
        data = metadata()
        selected = select_additions(data, {"4a.1"}, {"4a.2"}, {"4a.1-book-0.mp4"})
        self.assertEqual(len(selected), 16)
        self.assertEqual({r["signer"] for r in selected}, {"4a.1"})
        for word in WORDS:
            names = [r["filename"] for r in selected if r["word"] == word]
            self.assertEqual(names, sorted(names))
            self.assertEqual(len(names), 4 if word in KNOWN else 2)
        self.assertNotIn("4a.1-book-0.mp4", [r["filename"] for r in selected])
        self.assertEqual(
            selected, select_additions(data, {"4a.1"}, {"4a.2"}, {"4a.1-book-0.mp4"})
        )

    def test_selection_rejects_overlapping_people_and_unsafe_names(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            select_additions(metadata(), {"4a.1"}, {"4a.1"}, set())
        data = metadata()
        data["book"]["train"]["orig_name"][999] = "../4a.1-book-1.mp4"
        with self.assertRaisesRegex(ValueError, "unsafe"):
            select_additions(data, {"4a.1"}, set(), set())

    def test_reserved_test_bytes_and_test_rows_are_rejected(self):
        plan = {"training_people": ["4a.1"], "excluded_people": ["4a.2"]}
        with self.assertRaisesRegex(ValueError, "Reserved"):
            validate_development([row(digest="old-test")], plan, {"old-test"})
        with self.assertRaisesRegex(ValueError, "final test rows"):
            validate_development([row(split="test")], plan, set())

    def test_protected_person_and_cross_split_group_are_rejected(self):
        plan = {"training_people": ["4a.1"], "excluded_people": ["4a.2"]}
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            validate_development([row(person="popsign:4a.2")], plan, set())
        rows = [
            row(),
            row(
                person="popsign:4a.2",
                split="validation",
                digest="second",
                identity="second",
            ),
        ]
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            validate_development(rows, plan, set())

    def test_valid_development_keeps_validation_and_rejects_duplicates(self):
        plan = {"training_people": ["4a.1"], "excluded_people": ["4a.2"]}
        rows = [
            row(),
            row(
                person="popsign:4a.2",
                split="validation",
                digest="second",
                group="second",
                identity="second",
            ),
        ]
        validate_development(rows, plan, {"untouched-test"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_development(rows + [row(identity="duplicate")], plan, set())


if __name__ == "__main__":
    unittest.main()
