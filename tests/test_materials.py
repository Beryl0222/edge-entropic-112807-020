"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(not tensors["visible"][-1].any())
        self.assertTrue(events["ownership"]["1"][5] != events["ownership"]["2"][5])
        self.assertTrue(tensors["q"].shape[-1] == tensors["k"].shape[-1])
        self.assertTrue(tensors["v"].shape[0] == tensors["k"].shape[0])

    def test_cap_replacement_uses_the_original_ownership(self):
        capture = manifest()
        replacements = [event for event in capture["events"] if event[0] == "replace-caps"]
        for _, original, revised, cap_field in replacements:
            roots = capture["ownership"][str(original)]
            self.assertIn(["forward", revised], capture["events"])
            self.assertEqual(set(roots), set(capture[cap_field]))
            for lower, upper in capture[cap_field].values():
                self.assertTrue(0 <= lower <= upper <= 1)
