"""Request and resume semantics of the production Global engine."""
from unittest.mock import patch

from global_closeup_mode import parse_args
from global_closeup_record import digest, publication_campaign, resolve


def selection(profile):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        if profile["campaign"].get("preserve_joins"):
            from global_closeup_preserved_test import test_selection
            test_selection(root, resolve()[0], profile)
            return
        chosen = root/"large_joins"
        atlas = chosen/"partition/assembly"
        census = atlas/"census/census.json"
        census.parent.mkdir(parents=True)
        census.write_text("{}")
        decision = chosen/"result.json"
        decision.write_text(json.dumps(dict(atlas=str(atlas))))
        (root/"result.json").write_text("{}")
        contract = dict(profile["campaign"], sha256=profile["sha256"], balance=True)
        for d in (root, chosen):
            (d/"campaign.json").write_text(json.dumps(dict(contract=contract)))
        receipt = root/"recovery.json"
        receipt.write_text(json.dumps(dict(selected_campaign=str(chosen), atlas=str(atlas),
            result_sha256=digest(decision), census_sha256=digest(census),
            review=dict(review_lines=1), readback=dict(total=1))))
        for requested in (root, chosen):
            assert publication_campaign(requested, profile) == chosen
        loser = root/"recovery_2"
        loser.mkdir()

        def refused(path):
            try:
                publication_campaign(path, profile)
            except ValueError:
                return
            raise AssertionError("Accepted an unverified campaign")

        refused(loser)
        for path in (census, decision, chosen/"campaign.json"):
            before = path.read_bytes()
            path.write_text(json.dumps(dict(contract=dict(contract, radius=12))))
            refused(root)
            path.write_bytes(before)
        receipt.unlink()
        refused(chosen)


def history():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from global_closeup_intake import check_parent
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = "source_line01"
        row = dict(name=name, line=0, sheet="source", dir=name, page_box=[4, 8, 100, 50],
                   width=100, height=50)
        original = dict(sheet="source", volume="fixed")
        addition = dict(id="cu1", line=name, line_index=0, page_rect=[16, 20, 110, 84])
        updated = dict(original, patches=[addition])
        live = dict(row, page_box=[4, 8, 106, 76], width=106, height=76)
        folder = root/"closeups/cu1"
        folder.mkdir(parents=True)
        (root/name).mkdir()
        (root/name/"region.json").write_text(json.dumps(dict(live, closeups=["cu1"])))
        (folder/"request.json").write_text(json.dumps(dict(sheet="source", id="cu1", line=name)))
        (folder/"state.json").write_text(json.dumps(dict(id="cu1", state="accepted")))
        assert check_parent(original, updated, [row], {name: live}, root)["accepted_edits"] == 1
        for bad, active in [(dict(updated, volume="changed"), live), (updated, dict(live, width=107)),
                            (original, live)]:
            try:
                check_parent(original, bad, [row], {name: active}, root)
            except ValueError:
                continue
            raise AssertionError("An unrelated parent change was accepted")


def main():
    history()
    exe, profile = resolve()
    selection(profile)
    assert profile["selection"] == dict(minimum_pixels=1024, minimum_faces=3)
    for kind in ("--sheet", "--job-dir", "--source"):
        args = parse_args([kind, "example", "--out", "test"])
        assert args.exe == exe and args.balance == (kind != "--source")
        assert args.preserve_joins == profile["campaign"].get("preserve_joins", False)
        assert (args.recovery_passes, args.neighbours, args.radius, args.step) == (6, 6, 32, 4)
        for name in ("recover", "converge", "join_large", "groups_first", "recover_scan", "keep_faces",
                     "small_pieces", "portion_support", "pair_edges", "receiver_fits", "fit_joints",
                     "refit_whole", "contour_poses", "reroute", "exact_pack", "orient", "stagger"):
            assert getattr(args, name), name
    for override in (["--radius", "24"], ["--recovery-passes", "2"], ["--exe", __file__]):
        try:
            parse_args(["--sheet", "example", "--out", "test", *override])
        except ValueError:
            continue
        raise AssertionError(override)
    trial = parse_args(["--sheet", "example", "--out", "test", "--experimental", "--exe", str(exe)])
    assert not trial.recover and trial.radius == 24
    import global_closeup_record as record
    real = record.digest
    with patch.object(record, "digest", lambda p: "0"*64 if p.suffix == ".dll" else real(p)):
        try:
            resolve()
        except ValueError:
            pass
        else:
            raise AssertionError("A mismatched native library was accepted")
    print(profile["engine"], exe, "Global registry, libraries and defaults passed.")


if __name__ == "__main__":
    main()
