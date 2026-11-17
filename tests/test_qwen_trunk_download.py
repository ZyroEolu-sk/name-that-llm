import unittest
import json
import struct
from tools.download_qwen_trunk import pack_header, selected

class TrunkDownloadTests(unittest.TestCase):
    def test_keeps_embedding_norm_and_only_first_27_layers(self):
        self.assertTrue(selected('model.embed_tokens.weight'))
        self.assertTrue(selected('model.norm.weight'))
        self.assertTrue(selected('model.layers.26.mlp.up_proj.weight.absmax'))
        self.assertFalse(selected('model.layers.27.mlp.up_proj.weight'))
        self.assertFalse(selected('lm_head.weight'))

    def test_repacked_offsets_copy_exact_source_bytes(self):
        raw = b'AAAABBBBCCCCDDDD'
        hdr = {'__metadata__': {'format': 'pt'},
               'lm_head.weight': {'dtype': 'U8', 'shape': [4], 'data_offsets': [0, 4]},
               'model.layers.26.a': {'dtype': 'U8', 'shape': [4], 'data_offsets': [4, 8]},
               'model.layers.27.a': {'dtype': 'U8', 'shape': [4], 'data_offsets': [8, 12]},
               'model.norm.weight': {'dtype': 'U8', 'shape': [4], 'data_offsets': [12, 16]}}
        new, prefix, segments, size = pack_header(hdr)
        self.assertEqual(size, 8)
        self.assertEqual(len(prefix) % 8, 0)
        self.assertEqual(json.loads(prefix[8:8 + struct.unpack('<Q', prefix[:8])[0]]), new)
        copied = bytearray(size)
        for a, b, dest in segments: copied[dest:dest+b-a] = raw[a:b]
        self.assertEqual(bytes(copied), b'BBBBDDDD')
        self.assertEqual(new['model.norm.weight']['data_offsets'], [4, 8])

if __name__ == '__main__': unittest.main()
