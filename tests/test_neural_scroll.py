"""scripts/flatten/neural_scroll: the promises the package makes, each against an independent calculation.

The whole chain is tested by scripts/flatten/neural_scroll/demo.py, which rolls up a sheet and knows the answer.
Skipped without PyTorch, SciPy and tifffile."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flatten/neural_scroll"))
try:
    import numpy as np
    import scipy
    import tifffile
    import torch
except ImportError as missing:
    if __name__ == "__main__":
        print(f"skipped: {missing}", file=sys.stderr)
        sys.exit(77)                            # ctest reports this as skipped
    raise unittest.SkipTest(str(missing))

import anchors
import contact_order
import demo
import export
import field
import flatten
import frame as fr
import local_fit
import mesh_evidence
import refine
import run
import scan_policy
import train
import volume
from query import Surface


def quiet(f, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kw)


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.net = field.MLP(width=48, depth=1, turns=9, height=128)
        for p in self.net.parameters():         # far from the calm start: the promises must hold for any weights
            torch.nn.init.normal_(p, std=.6)
        self.phi, self.z = torch.rand(3000), torch.rand(3000) * 128

    def test_turns_never_touch_or_swap(self):
        with torch.no_grad():
            r = self.net(self.phi, self.z)
        self.assertEqual(tuple(r.shape), (3000, 9))
        self.assertGreaterEqual(float((r[:, :-1] - r[:, 1:]).min()), field.PITCH_MIN - 1e-2)
        self.assertGreater(float(r.min()), 0)

    def test_the_sheet_goes_on_across_the_seam(self):
        def radius_and_slope(p):
            phi = torch.full((200,), p, requires_grad=True)
            r = self.net(phi, self.z[:200])
            return r.detach(), torch.stack([torch.autograd.grad(r[:, k].sum(), phi, retain_graph=True)[0]
                                            for k in range(r.shape[1])], 1)
        (r0, s0), (r1, s1) = radius_and_slope(0.), radius_and_slope(1.)
        self.assertGreater(float(s0.abs().max()), 1.)           # the sheet does lean here, so equal slopes mean something
        self.assertLess(float((r1[:, :-1] - r0[:, 1:]).abs().max() / r0.max()), 1e-3)
        self.assertLess(float((s1[:, :-1] - s0[:, 1:]).abs().max() / s0.abs().max()), 1e-3)

    def test_winding_rank_counts_the_turns_outside(self):
        layers = torch.tensor([[90., 70., 50., 30.]]).expand(4, 4)
        rank = field.winding_rank(layers, torch.tensor([90., 70., 50., 30.]))
        self.assertTrue(torch.allclose(rank, torch.arange(4.), atol=.02))

    def test_placement_loss_needs_no_detector(self):
        from types import SimpleNamespace
        obs = torch.tensor([[.5, 20., 2., 75., 1.]])
        rays = torch.arange(32)
        frame = SimpleNamespace(angles=16)
        loss, terms = train.objective(self.net, obs, rays, None, 0., frame)
        self.assertEqual(float(terms[-1]), 0.)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters()))
        with self.assertRaisesRegex(ValueError, "zero detector weight"):
            train.objective(self.net, obs, rays, None, 1., frame)

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.pt"
            torch.save(dict(architecture=dict(width=48, depth=1, turns=9, height=128), model=self.net.state_dict()), path)
            again = field.load_model(path)
        with torch.no_grad():
            self.assertTrue(torch.equal(again(self.phi, self.z), self.net(self.phi, self.z)))


class NativePlacement(unittest.TestCase):
    def test_source_identifies_the_acquisition_and_native_volume(self):
        pin = dict(scroll="PHerc0139", scan="20250720065842", volume="20250728140407", level=0, microns=9.362,
                   url=scan_policy.HOST + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
        self.assertEqual(scan_policy.require_native(**pin), pin)
        for key, other in [("scan", pin["volume"]), ("volume", pin["scan"]), ("level", 1),
                           ("url", pin["url"][:-1] + "1"), ("microns", 9.596), ("scroll", "PHerc0257")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                scan_policy.require_native(**{**pin, key: other})

    def test_one_vote_per_cell_and_no_reversed_holdout_leakage(self):
        a, b = np.triu_indices(40, 1)
        test = contact_order.reserved(a, b, 40)
        self.assertTrue(test.any() and (~test).any())
        np.testing.assert_array_equal(test, contact_order.reserved(b, a, 40))
        pair = dict(inner=np.r_[a, b], outer=np.r_[b, a], e=np.r_[a * 0, a * 0 + 2],
                    d=np.full(2 * len(a), 11.), cell=np.zeros(2 * len(a), int))
        (i, j, delta, weights), check = contact_order.contact_data(pair, 40, 11.)
        np.testing.assert_array_equal(i * 40 + j, (a * 40 + b)[~test])
        np.testing.assert_allclose(delta, 1.)
        np.testing.assert_allclose(weights, 1.)
        self.assertEqual(check(np.zeros(40))["adjacent"]["pairs"], test.sum())

    def test_normal_projection_and_layer_direction(self):
        xyz = np.array([[5, 0, 10], [5, 0, 21]])
        norm = np.array([[0, 0, 1], [0, 0, -1]])
        axis = np.array([[0, 0, 0], [10, 0, 0]])
        events = contact_order.mesh_contacts(xyz, norm, [0, 1], np.zeros(2), axis)
        np.testing.assert_array_equal(events["inner"], [0, 0])
        np.testing.assert_array_equal(events["outer"], [1, 1])
        np.testing.assert_allclose(events["d"], 11.)
        obs = np.array([[0., 5., 0., 10., 1.], [0., 5., 0., 21., 1.]])
        edges, _ = contact_order.contact_data(events, 2, 11.)
        offsets, _ = contact_order.estimate(edges, np.arange(2), obs, np.zeros(2), 2)
        self.assertEqual(offsets[0] - offsets[1], 1)
        same = contact_order.mesh_contacts(xyz, norm, [0, 0], np.zeros(2), axis)
        self.assertEqual(len(same["inner"]), 0)
        with self.assertRaisesRegex(ValueError, "azimuth"):
            contact_order.mesh_contacts(xyz, norm, [0, 1], np.full(2, .2), axis)


class LocalFit(unittest.TestCase):
    def test_match_and_fit_rims_without_reflection(self):
        uv = np.array([[10, 5], [20, 30], [110, 8], [150, 50], [210, 30]], float)
        xyz = np.column_stack((uv, np.ones(len(uv))))
        norm = np.tile([0., 0., 1.], (len(uv), 1))
        rim = local_fit.match_rims((uv, xyz, norm), (uv + [3., 4.], xyz + [0., 1., 0.], -norm))
        r, t, before, after = local_fit.register(rim, [0, 0, 256, 64], 0)
        self.assertEqual(before, dict(count=2, median=5., p90=5.))
        self.assertLess(after["median"], 1.e-8)
        np.testing.assert_allclose(uv @ r + t, uv + [3., 4.])
        mirror, _ = local_fit.align(uv, uv * [-1., 1.])
        self.assertAlmostEqual(np.linalg.det(mirror), 1.)

    def test_hold_out_whole_blocks_and_reload_fit(self):
        uv = np.mgrid[0:128:8, 0:128:8].reshape(2, -1).T.astype("f4")
        zyx = np.column_stack((uv, 30 + uv[:, 0] * .25))
        held = local_fit.split_blocks(uv, 128, 128)
        self.assertTrue(held.any() and (~held).any())
        np.testing.assert_array_equal(held, local_fit.split_blocks(uv + 7, 128, 128))
        model = local_fit.train_on(uv[~held], zyx[~held], 128, 128, steps=2, device="cpu")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local.pt"
            torch.save(model.state_dict(), path)
            loaded = local_fit.load_model(path, 128, 128)
            with self.assertRaisesRegex(ValueError, "window size"):
                local_fit.load_model(path, 127, 128)
        pred, prior = local_fit.predict(loaded, uv[held])
        np.testing.assert_allclose(pred, local_fit.predict(model, uv[held])[0])
        np.testing.assert_allclose(prior, zyx[held], atol=.02)


class Labels(unittest.TestCase):
    def test_fit_and_resume_find_the_turns_with_missing_mesh(self):
        # Seven turns winding in the negative direction. Remove every third patch so even the fuller
        # rays see fewer than five turns on average. The grid has no assembly or turn information.
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            root, axis, grid, prediction = base / 'fit', base / 'given.csv', base / 'grid', base / 'prediction.zarr'
            axis.write_text('z,y,x\n0,128,128\n64,128,128\n')
            mesh = grid / 'z0_y0_x0/z0_y0_x0_step12_final/z0_y0_x0_step12_final_all.vmesh'
            mesh.parent.mkdir(parents=True)
            t = np.arange(7 * 128 + 1) / 128
            r = 115 - 12 * t
            y, x = 128 - r * np.sin(math.tau * t), 128 + r * np.cos(math.tau * t)
            vertices = np.vstack([np.column_stack((np.full_like(t, z), y, x)) for z in (0., 63.)])
            i = np.arange(len(t) - 1)
            tri = np.array([[0, 1, len(t)], [1, len(t) + 1, len(t)]])
            faces = (i[(i // 8) % 3 != 0, None, None] + tri).reshape(-1, 3)
            demo.write_mesh(mesh, vertices, faces, np.zeros(len(vertices)))
            # An empty prediction exercises the remaining stages without telling the MLP where the sheet is.
            prediction.mkdir()
            shape = [64, 256, 256]
            fr.write(prediction / '.zarray', dict(shape=shape, chunks=shape, dtype='|u1', compressor=None,
                                                 order='C', filters=None, zarr_format=2, fill_value=0))
            np.zeros(shape, 'u1').tofile(prediction / '0.0.0')
            settings = dict(steps=1, refit=1, width=24, depth=1, batch=64, rays=32, span='data')
            result = quiet(run.fit, root, [0, 64, 0, 256, 0, 256], axis, grid, prediction, device='cpu',
                           spacing=16., cell=12, settings=settings, frame_settings=dict(angles=32, direction=-1))
            self.assertLess(fr.read(root / 'oriented.json')['crossings_90'], 5.5)
            self.assertEqual(result['labels']['turn_source'], 'phase')
            self.assertEqual(result['train']['architecture']['turns'], 7)
            self.assertEqual(result['layout']['turns'], 7)
            obs = np.load(root / 'observations.npy')
            expected = np.rint((115 - obs[:, 3]) / 12 - obs[:, 0])
            self.assertGreater(np.mean(obs[:, 2] == expected), .99)

            # Force the low-confidence path, then an old fixed count. Neither should pin a later automatic run.
            self.assertEqual(quiet(anchors.run, root, margin=1.)['turn_source'], 'linear_depth')
            self.assertEqual(quiet(anchors.run, root, 9)['turns'], 9)
            resumed = quiet(run.fit, root, None, None, None, prediction, start='labels', device='cpu', settings=settings)
            self.assertEqual(resumed['labels']['inputs'], result['labels']['inputs'])
            self.assertEqual(fr.load(root).turns, 7)
            self.assertEqual(fr.read(root / 'inputs.json')['turns'], 7)
            self.assertEqual(resumed['layout']['turns'], 7)

    def test_free_winding_ignores_the_depth_origin_and_isolated_end_labels(self):
        for count in (5, 19, 97):
            with self.subTest(count=count):
                t = (np.arange(count * 256) + .5) / 256
                depth, phi = .68 * t - 17., t % 1.
                fitted = np.interp(depth, *anchors.follow(depth, phi))
                phase = fitted - phi
                ranks = np.r_[-300., np.rint(phase), 300.]
                lo, hi = anchors.supported_range(ranks, np.ones_like(ranks), np.ptp(depth))
                self.assertEqual(hi - lo + 1, count)
                np.testing.assert_array_equal(np.rint(phase) - lo, np.floor(t))

    def test_the_small_inner_turns_still_count(self):
        # Uniform sampling by area gives a turn at twice the radius twice as many points.
        radii = np.arange(150, 2, -1)
        rank = np.repeat(np.arange(len(radii)), radii)
        lo, hi = anchors.supported_range(rank, 1. / radii[rank], 110.)
        self.assertEqual((lo, hi), (0, len(radii) - 1))

    def test_follow_undoes_an_uneven_depth(self):
        rng = np.random.default_rng(1)
        true = rng.uniform(0, 14, 40000)
        bent = 14 * (true / 14) ** 1.35                         # up to 1.3 turns off in the middle
        t = np.clip(bent + rng.normal(0, .05, len(true)), 0, 13.999)
        phi = true % 1
        self.assertLess(np.mean(np.rint(t - phi) == true - phi), .6)
        fixed = np.interp(t, *anchors.follow(t, phi, 14))
        self.assertGreater(np.mean(np.abs(np.rint(fixed - phi) - (true - phi)) < .01), .99)
        mirrored = np.interp(t, *anchors.follow(t, -phi % 1, 14))
        self.assertGreater(anchors.agreement(fixed, phi) - anchors.agreement(mirrored, -phi % 1), .3)

    def test_angles_without_order_do_not_beat_chance(self):
        rng = np.random.default_rng(2)
        t, phi = rng.uniform(0, 30, 60000), rng.random(60000)
        a, b = (anchors.agreement(np.interp(t, *anchors.follow(t, q, 30)), q) for q in (phi, -phi % 1))
        self.assertLess(abs(a - b), .05)


class Refinement(unittest.TestCase):
    @staticmethod
    def scalar(x, prior, weight, target, volume, sigma, pull):
        """One round of refine.relax written out for one radius at a time."""
        rows, angles, turns = x.shape
        radii = volume.shape[2]
        out = np.empty_like(x)
        for h in range(rows):
            for a in range(angles):
                for k in range(turns):
                    v = x[h, a, k]
                    if a:
                        left = x[h, a - 1, k]
                    else:
                        left = x[h, angles - 1, k - 1] if k else v
                    if a < angles - 1:
                        right = x[h, a + 1, k]
                    else:
                        right = x[h, 0, k + 1] if k < turns - 1 else v
                    up, down = x[h - 1, a, k] if h else v, x[h + 1, a, k] if h < rows - 1 else v
                    inside, outside = x[h, a, k + 1] if k < turns - 1 else 2., x[h, a, k - 1] if k else radii + 244.
                    mass = moment = 0.
                    for du in range(-8, 9):
                        at = int(math.floor(v + .5)) + du
                        u = volume[h, a, at] / 255 if 0 <= at < radii else 0.
                        g = u * u * math.exp(-.5 * (at - v) ** 2 / sigma ** 2)
                        mass, moment = mass + g, moment + g * (at - v)
                    s = min(1.7, 1200 / max(v, 200.))
                    w = weight[h, a, k]
                    move = (pull * moment / (.095 + mass) + .29 * s * ((left + right) / 2 - v)
                            + .26 * ((up + down) / 2 - v) + .018 * (prior[h, a, k] - v) + w * (target[h, a, k] - v))
                    v1 = v + min(2.5, max(-2.5, move / (1 + w + .29 * s)))
                    out[h, a, k] = max((v + inside + 3.5) / 2, min(v1, (v + outside - 3.5) / 2))
        return out

    def test_relax_matches_the_formula_in_any_block_size(self):
        rng = np.random.default_rng(3)
        rows, angles, turns, radii = 5, 8, 4, 90
        x = 80 - 18. * np.arange(turns) - 18 * np.arange(angles)[:, None] / angles + rng.uniform(-5, 5, (rows, 1, 1))
        x = x + rng.uniform(-3, 3, x.shape)
        prior, target = x + rng.normal(0, 2, x.shape), x + rng.normal(0, 6, x.shape)
        weight = rng.uniform(0, 2.5, x.shape) * (rng.random(x.shape) < .4)
        vol = rng.integers(0, 256, (rows, angles, radii), 'u1')
        want = self.scalar(x, prior, weight, target, vol, 2.5, .31)
        args = [torch.tensor(q, dtype=torch.float64) for q in (x, prior, weight, target)]
        for block in (2, 16):
            got = refine.relax(*args, torch.tensor(vol), 2.5, .31, block).numpy()
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
        self.assertGreaterEqual((want[:, :, :-1] - want[:, :, 1:]).min(), 3.5 - 1e-9)


class Meshes(unittest.TestCase):
    def test_points_are_even_by_area_not_by_triangle(self):
        v = np.array([[0, 0, 0], [0, 0, 300], [0, 300, 0], [50, 0, 0], [50, 0, 100], [50, 100, 0]], 'f4')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.vmesh"
            demo.write_mesh(path, v, np.array([[0, 1, 2], [3, 4, 5]]), np.array([0, 0, 0, 1, 1, 1]))
            info = quiet(mesh_evidence.sample_set, path, Path(folder) / "mesh.samples", spacing=10.)
            s = np.fromfile(Path(folder) / "mesh.samples", mesh_evidence.SAMPLE)
            self.assertAlmostEqual(info['area'], 50000, delta=1)
            big = s['zyx'][:, 0] < 25
            self.assertAlmostEqual(big.mean(), .9, delta=.01)
            self.assertEqual(set(s['chart'][big]), {0})
            self.assertTrue(np.allclose(np.abs(s['normal']), [1, 0, 0]))
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaisesRegex(ValueError, 'truncated'):
                mesh_evidence.mesh(path)


class Reader(unittest.TestCase):
    def test_boxes_across_chunks_edges_and_gaps(self):
        rng = np.random.default_rng(6)
        full = rng.integers(1, 255, (40, 48, 56), 'u1')
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "v.zarr" / "0"
            store.mkdir(parents=True)
            (store / ".zarray").write_text(json.dumps(dict(shape=full.shape, chunks=[16] * 3, dtype='|u1', fill_value=0,
                                                           order='C', filters=None, compressor=None, zarr_format=2)))
            pad = np.pad(full, ((0, 8), (0, 0), (0, 8)))
            for i, j, k in np.ndindex(3, 3, 4):
                if (i, j, k) == (1, 1, 1):                      # never written, so zero
                    full[16:32, 16:32, 16:32] = 0
                    continue
                pad[16 * i:16 * i + 16, 16 * j:16 * j + 16, 16 * k:16 * k + 16].tofile(store / f'{i}.{j}.{k}')
            vol = volume.Volume(Path(folder) / "v.zarr")
            for lo, hi, stride in (((0, 0, 0), (40, 48, 56), 1), ((-5, 3, 10), (37, 60, 41), 4), ((7, 15, 15), (9, 17, 17), 1),
                                   ((3, -9, 50), (39, 5, 70), 4), ((90, 0, 0), (95, 5, 5), 1)):
                want = np.zeros([b - a for a, b in zip(lo, hi)], 'u1')
                a, b = np.maximum(lo, 0), np.minimum(hi, full.shape)
                if (a < b).all():
                    want[tuple(slice(p - q, r - q) for p, q, r in zip(a, lo, b))] = full[tuple(map(slice, a, b))]
                np.testing.assert_array_equal(vol.box(lo, hi, stride), want[::stride])
            self.assertGreater(vol.missing, 0)


class Strip(unittest.TestCase):
    """A synthetic roll r = 200 - 16 t whose length is known, on an axis that leans."""
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        z = np.arange(100, 165.)
        np.savetxt(cls.root / 'given.csv', np.column_stack((z, 300 + .1 * z, 400 + 0 * z)), delimiter=',', header='z,y,x')
        fr.create(cls.root, [100, 164, 100, 550, 200, 650], cls.root / 'given.csv', angles=1024, radii=260)
        fr.write(cls.root / 'frame.json', {**fr.read(cls.root / 'frame.json'), 'turns': 6})
        (cls.root / 'fit').mkdir()
        cls.t = np.arange(6 * 1024) / 1024
        radii = np.repeat((200 - 16 * cls.t)[None], 16, 0).astype('f4')
        np.save(cls.root / 'fit' / 'radii.npy', radii.reshape(16, 6, 1024))
        prediction = np.zeros((16, 1024, 260), 'u1')
        for k in range(6):
            prediction[:, np.arange(1024), np.rint(radii[0].reshape(6, 1024)[k]).astype(int)] = 255
        prediction[:, :, 175:] *= (np.arange(1024) >= 400)[None, :, None]           # no papyrus here on turns 0 and 1
        np.save(cls.root / 'f0.npy', prediction)
        cls.layout = quiet(flatten.run, cls.root, 'cpu')
        cls.surface = Surface(cls.root)

    @classmethod
    def tearDownClass(cls):
        del cls.surface
        import gc
        gc.collect()                                            # Windows keeps mapped files busy
        cls.folder.cleanup()

    def test_length_of_the_strip(self):
        t = np.linspace(0, 6, 400001)
        r = 200 - 16 * t
        length = np.hypot(np.diff(r), np.diff(t) * 2 * np.pi * (r[1:] + r[:-1]) / 2).sum()
        self.assertAlmostEqual(self.layout['native_length'] / length, 1., delta=.003)

    def test_a_pixel_is_a_voxel_and_lies_on_the_sheet(self):
        x = np.arange(100, self.layout['strip_width'] - 100, 1.)
        p = self.surface.xyz(x, np.full_like(x, 30))
        self.assertAlmostEqual(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)), 1., delta=.01)
        t, z, r = self.surface.place(x, 30.)
        np.testing.assert_allclose(r, 200 - 16 * t, atol=.02)
        cy, cx = 300 + .1 * p[:, 2], 400.
        np.testing.assert_allclose(np.hypot(p[:, 1] - cy, p[:, 0] - cx), r, atol=1e-3)
        self.assertTrue((np.diff(t) > 0).all())
        with self.assertRaises(ValueError):
            self.surface.place(self.layout['strip_width'], 0)

    def test_folds_do_not_run_backwards(self):
        rng = np.random.default_rng(8)
        du = rng.exponential(4., (12, 300))
        u = flatten.poisson(du, rng.normal(0, 30, (11, 301)))
        self.assertGreater(np.diff(u, axis=1).min(), 0)
        np.testing.assert_allclose(u[:, [0, -1]], np.repeat([[0, du.mean(0).sum()]], 12, 0), atol=1e-6)

    def test_tifxyz_export(self):
        names = quiet(export.run, self.root, self.root / 'segments', step=8, window=10 ** 6)
        folder = self.root / 'segments' / names[0]
        meta = json.loads((folder / 'meta.json').read_text())
        x, y, z = (tifffile.imread(folder / (c + '.tif')) for c in 'xyz')
        self.assertEqual((x.dtype, x.shape), (np.dtype('f4'), z.shape))
        ok = z > 0
        self.assertTrue((ok == (x != -1)).all() and (~ok).any())
        row = len(z) // 2
        step = np.hypot(np.diff(x[row]), np.diff(y[row]))[ok[row, 1:] & ok[row, :-1]]
        # VC3D reads the scale as grid points a voxel. Eight voxels apart is 1/8.
        self.assertAlmostEqual(np.median(step) * meta['scale'][0], 1., delta=.02)
        t = self.surface.place(np.arange(0, self.layout['strip_width'], 8.), 30.)[0]
        gap = (t < 1.3) & (t % 1 > .05) & (t % 1 < .34)
        self.assertFalse(ok[row, gap[:ok.shape[1]]].any())      # nothing is exported where there is no papyrus


class Frames(unittest.TestCase):
    def test_refusals(self):
        with tempfile.TemporaryDirectory() as folder:
            axis = Path(folder) / 'axis.csv'
            axis.write_text('z,y,x\n0,50,50\n64,50,50\n')
            fr.create(folder, [0, 64, 0, 100, 0, 100], axis)
            axis.write_text('z,y,x\n0,50,50\n64,50,50\n')
            with self.assertRaisesRegex(ValueError, 'cover the box'):
                fr.create(folder, [0, 80, 0, 100, 0, 100], axis)
            axis.write_text('z,y,x\n0,50,50\n64,50,50\n')
            with self.assertRaisesRegex(ValueError, 'multiples of 8'):
                fr.create(folder, [0, 60, 0, 100, 0, 100], axis)


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    unittest.main()
