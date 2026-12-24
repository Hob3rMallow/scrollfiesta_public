"""Small regression tests for rejecting and repairing exposed point contacts."""
from io import BytesIO
from pathlib import Path
import struct
import tempfile
import unittest

import global_closeup_corner_guard as guard


class CornerTests(unittest.TestCase):
    def test_only_one_private_vertex(self):
        faces = struct.pack("<12I", 0,1,2, 1,2,3, 2,4,5, 5,6,7)
        self.assertEqual(guard.private_vertex(faces,100,102,(2,4,5)),4)
        with self.assertRaises(ValueError):
            guard.private_vertex(faces,100,103,(5,6,7))  # ambiguous
        with self.assertRaises(ValueError):
            guard.private_vertex(faces,100,101,(2,4,5))  # different face
        with self.assertRaises(ValueError):
            guard.private_vertex(faces+struct.pack("<3I",4,5,7),100,102,(2,4,5))

    def test_unchanged_bytes_and_order(self):
        for i in (0,2,4):
            guard.compare_streams(BytesIO(b"abcde"),BytesIO(b"abcde"[:i]+b"abcde"[i+1:]),5,1,i)
        with self.assertRaises(ValueError):
            guard.compare_streams(BytesIO(b"abcde"),BytesIO(b"adbe"),5,1,2)
        with self.assertRaises(ValueError):
            guard.compare_streams(BytesIO(b"abcde"),BytesIO(b"abd"),5,1,2)

    def test_face_remap(self):
        before = struct.pack("<9I",0,1,2,1,2,3,1,2,4)
        after = struct.pack("<6I",0,1,2,1,2,3)
        guard.compare_streams(BytesIO(before),BytesIO(after),3,12,1,3)
        with self.assertRaises(ValueError):
            guard.compare_streams(BytesIO(before),BytesIO(after),3,12,1,2)
        with self.assertRaises(ValueError):
            guard.compare_streams(BytesIO(before),BytesIO(after[:-1]+b"\1"),3,12,1,3)

    def test_isolated_sample(self):
        head = guard.FROZEN.pack(b"GCSECT2",2,2,2,2)
        chunk = bytearray(guard.GRID.pack(7,1,2,0,3,0.,0.,1.,3,1,2,2,0,4))
        for i in range(4):
            chunk += guard.NODE.pack(7.,8.,float(i),0.,0.,1.,11 if i<3 else -1,1234,i%2,i//2)
        chunk += struct.pack("<I",1)+bytes(112)
        original = head+chunk+chunk
        point = dict(section=1,region=7,grid=[0,1],point=[7.,8.,2.],chart=11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"sections.bin"
            path.write_bytes(original)
            edits = guard.edits(path,point)
            self.assertEqual(path.read_bytes(),original)
            a = len(head)+len(chunk)
            self.assertEqual(edits,[(a+48,struct.pack("<II",3,1),struct.pack("<II",2,2)),
                (a+72+2*36+24,struct.pack("<i",11),struct.pack("<i",-1))])
            for extra in (dict(grid=[0,0]),dict(section=2),dict(region=8),dict(chart=10)):
                with self.assertRaises(ValueError):
                    guard.edits(path,dict(point,**extra))


if __name__=="__main__":
    unittest.main()
