"""Regression tests for disconnected islands in overlapping X columns.

Run with GLOBAL_CLOSEUP_PIXELS pointing at the built sample ownership library
to also test a complete native raster including an exact boundary contact.
"""
import csv
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import global_closeup_components as charts


class ConnectedCharts(unittest.TestCase):
    def test_pixel_centres_and_tray_selection(self):
        # One half-pixel face from PHerc0175A, in a depth-four frame.
        triangle = np.array([[17522317.50362675,1025.281977510392],
                             [17522318.782527875,1025.885642908687],
                             [17522317.841244612,1026.2232607719172]])
        charts.check_centres([triangle])
        with self.assertRaisesRegex(ValueError, 'real pixel centre'):
            charts.check_centres([triangle-triangle.mean(axis=0)+[1.5,1.5]])
        with self.assertRaisesRegex(ValueError, 'real pixel centre'):
            charts.check_centres([[(0,0),(1,0),(0,1)]])
        with self.assertRaisesRegex(ValueError, 'Invalid zero'):
            charts.check_centres([triangle[::-1]])
        counts = np.array([[1,250000,0],[1,70,0],[1,0,0],[1,40,0],[0,0,0]])
        size = np.array([[501,501],[10,9],[3,3],[11,12],[1,1]])
        parent = np.array([0,1,0,0,-1])
        pages = list(charts.pages(parent,size,counts,{0:4,1:3}))
        self.assertEqual(pages, [[(0,0,0)],[(1,0,0)],[(3,0,0),(2,0,16)]])
        with self.assertRaisesRegex(ValueError, 'populated tray'):
            list(charts.pages(parent[:3],size[:3],counts[:3],{0:4,1:3}))

    def test_real_coverage_cannot_be_discarded(self):
        with TemporaryDirectory() as d:
            src = Path(d)
            frame = np.zeros(3, np.int32)
            labels = np.zeros(1, np.int32)
            tr = np.array([[0,1,2]],np.int32)
            uv = np.array([[0.,0.],[1.,0.],[0.,1.]])
            header = 'component,frame,rerasterized_pixels,bridge_pixels\n'
            for row, why in [('', 'record'), ('0,0,1,-1\n', 'Negative')]:
                (src/'components.csv').write_text(header+row)
                with self.assertRaisesRegex(ValueError, why):
                    charts.measure(src,uv,frame,frame,labels)
            (src/'components.csv').write_text(header+'0,0,0,0\n')
            parents, _, _, counts = charts.measure(src,uv,frame,frame,labels)
            with self.assertRaisesRegex(ValueError, 'real pixel centre'):
                charts.unsampled_faces(tr,labels,labels,parents,counts,uv)

    def test_point_contact(self):
        tr = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6], [7, 8, 9]], np.int32)
        labels, ids = charts.groups(tr, np.arange(4, dtype=np.int32), 10)
        self.assertTrue(np.all(ids[:7] == labels[0]))
        self.assertNotEqual(ids[6], ids[7])
        with self.assertRaises(ValueError):
            charts.groups(tr, labels, 11)

    def test_separate_main_and_small(self):
        counts = np.array([[1, n, 0] for n in (250000, 900000, 249999, 1, 50, 77)])
        sizes = np.array([[500, 500], [900, 1000], [500, 500], [4, 4], [10, 10], [14, 14]])
        pages = list(charts.pages(np.zeros(6, np.int32), sizes, counts, {0: 0}))
        self.assertEqual([len(r) for r in pages], [1, 1, 1, 3])
        for tray in pages[2:]:
            self.assertLess(sum(counts[i, 1] for i, _, _ in tray), charts.LIMIT)

    def test_rendered_main_across_blocks(self):
        import tifffile
        with TemporaryDirectory() as d:
            root = Path(d)
            blocks = [dict(col0=x, col1=x+300, mask=str(root/f"{x}.tif"), mask_shape=[500, 300])
                      for x in (0, 300)]
            total = 500*500
            report = dict(complete_px=total, covered_px=total, blocks=blocks)
            ledger = dict(covered_px=total, source_w=600, main_pieces=1, split_main_pieces=0,
                          piece_list=[[0,600,0,500,total,0,0]], line_list=[[0,500,0]],
                          fragment_list=[[0,0,0,600,0,500,0]])

            def measure(mask):
                self.assertEqual(np.count_nonzero(mask), total)
                for block in blocks:
                    tifffile.imwrite(block["mask"], mask[:, block["col0"]:block["col1"]])
                return charts.check_rendered_masks(root, report, ledger)

            mask = np.ones((500, 600), np.uint8)
            mask[100:350, 200:400] = 0
            self.assertEqual(measure(mask)["distant"], 0)
            ledger["line_list"][0][1] = 5000
            with self.assertRaisesRegex(ValueError, "Sparse main line"):
                measure(mask)
            ledger["line_list"][0][1] = 500

            # Identical surface count and bounding box, with a gap between islands.
            mask[:] = 1
            mask[:, 450:550] = 0
            with self.assertRaisesRegex(ValueError, "distant pixels"):
                measure(mask)
            mask[:] = 1
            mask[:, 500:] = 0
            with self.assertRaisesRegex(ValueError, "Padded main chart"):
                measure(mask)

    def test_reject_cross_frame_and_tray_promotion(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root/"result").mkdir()
            (root/"result/frames.csv").write_text(charts.COLUMNS+"\n0,0,501,501,2,1,250000,0\n1,533,11,11,2,1,100,0\n")
            (root/"connected.json").write_text(json.dumps(dict(stats=dict(main=1, total=250100))))
            good = dict(piece_fields="x0 x1 y0 y1 covered_px tray".split(),
                        piece_list=[[0,500,0,500,250000,0], [533,543,0,10,100,1]])
            self.assertEqual(charts.check_ledger(root, good)["minimum_fill"], 1.)
            for i, j, value in [(0, 1, 543), (0, 4, 249999), (1, 5, 0), (1, 4, 0)]:
                broken = json.loads(json.dumps(good))
                broken["piece_list"][i][j] = value
                with self.assertRaises(ValueError):
                    charts.check_ledger(root, broken)

    @unittest.skipUnless(os.getenv("GLOBAL_CLOSEUP_PIXELS"), "Build the sample ownership library")
    def test_same_x_and_pixel_contact(self):
        # Two disjoint 500x500 pieces thousands of rows apart, then two small
        # independent squares sharing a column of ten pixel centres.
        with TemporaryDirectory() as d:
            atlas = Path(d)/"assembly"
            dest = Path(d)/"review"
            src = atlas/"result"
            src.mkdir(parents=True)
            (atlas/"validation").mkdir()
            uv, faces = [], []
            for x, y, w in [(0, 0, 500), (0, 12000, 500), (0.5, 16000, 10), (10.5, 16000, 10)]:
                a = len(uv)
                uv.extend([(x,y), (x+w,y), (x+w,y+w), (x,y+w)])
                faces.extend([(a,a+1,a+2), (a,a+2,a+3)])
            nv, nf = len(uv), len(faces)
            with (src/charts.MESH).open("wb") as file:
                file.write(struct.pack("<8s4I5Q", b"VESMESH1",1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
                np.array([(0,y,x) for x,y in uv],"<f4").tofile(file)
                np.array(uv,"<f8").tofile(file)
                np.array(faces,"<i4").tofile(file)
            for name, size in charts.SIDECARS.items():
                (src/name).write_bytes(bytes(nv*size))
            np.zeros(nv,"<i4").tofile(src/charts.FRAME)
            np.repeat(np.arange(4,dtype="<i4"),2).tofile(src/"global_surface_component.i32")
            (src/"frames.csv").write_text(charts.COLUMNS+"\n0,0,501,16011,0,4,500210,0\n")
            (src/"components.csv").write_text("component,frame,rerasterized_pixels,bridge_pixels\n"+
                "".join(f"{i},0,{n},0\n" for i,n in enumerate((250000,250000,110,100))))
            dims = dict(vertices=nv, faces=nf)
            (atlas/"score.json").write_text(json.dumps(dict(mesh=dims,export=dict(render_strips=dict(total=500210)))))
            (atlas/"validation/audit.json").write_text(json.dumps(dict(**dims,incident=0,remaining_conflicts=0,out_of_band_faces=0)))
            lib = Path(os.environ["GLOBAL_CLOSEUP_PIXELS"])
            info = charts.connected(atlas,dest,lib)
            self.assertEqual((info["main"],info["groups"],info["tray"],info["shared_samples"]),(2,3,210,10))
            with (dest/"result/frames.csv").open() as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual([int(r["height"]) for r in frames[:2]], [501,501])
            self.assertGreater(int(frames[1]["x0"]), int(frames[0]["width"])+16)
            self.assertEqual(charts.connected(atlas,dest,lib), info)
            (dest/"result/frames.csv").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Changed connected review output"):
                charts.connected(atlas,dest,lib)
            # A physical face with no sample must remain on the nonempty
            # tray. Verify the original and translated native raster.
            dst = Path(d)/'including_subpixel'
            uv.extend([(1.50362675,904.281977510392),(2.782527875,904.885642908687),
                       (1.841244612,905.2232607719172)])
            faces.append((nv,nv+1,nv+2))
            nv, nf = len(uv), len(faces)
            with (src/charts.MESH).open('wb') as file:
                file.write(struct.pack('<8s4I5Q', b'VESMESH1',1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
                np.array([(0,y,x) for x,y in uv],'<f4').tofile(file)
                np.array(uv,'<f8').tofile(file)
                np.array(faces,'<i4').tofile(file)
            for name,size in charts.SIDECARS.items():
                (src/name).write_bytes(bytes(nv*size))
            np.zeros(nv,'<i4').tofile(src/charts.FRAME)
            comp = np.array([0,0,1,1,2,2,3,3,4],dtype='<i4')
            comp.tofile(src/'global_surface_component.i32')
            with (src/'components.csv').open('a') as file:
                file.write('4,0,0,0\n')
            dims = dict(vertices=nv,faces=nf)
            (atlas/'score.json').write_text(json.dumps(dict(mesh=dims,export=dict(render_strips=dict(total=500210)))))
            (atlas/'validation/audit.json').write_text(json.dumps(dict(**dims,incident=0,remaining_conflicts=0,out_of_band_faces=0)))
            extra = charts.connected(atlas,dst,lib)
            self.assertEqual([extra[k] for k in ('frames','groups','main','tray','total','unsampled_faces')],
                             [3,4,2,210,500210,1])
            out = dst/'result'
            tr = np.array(faces,'<i4')
            moved = np.fromfile(out/charts.MESH,'<f8',2*nv,offset=64+12*nv).reshape(-1,2)
            translated = np.fromfile(out/charts.FRAME,'<i4')
            self.assertTrue(np.all(translated[-3:]==2))
            labels, vertices = charts.groups(tr,comp,nv)
            charts.raster_contacts(out,tr,moved,translated,labels,vertices,lib,2)


if __name__ == "__main__":
    unittest.main()
