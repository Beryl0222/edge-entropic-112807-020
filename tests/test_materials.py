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
