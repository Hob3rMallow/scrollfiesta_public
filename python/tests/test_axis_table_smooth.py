from pathlib import Path
import sys


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from axis_table_smooth import output_z_range  # noqa: E402


def test_output_range_recovers_abstained_end_slabs_from_provenance() -> None:
    header = ["# slab 64 vox; z [4352, 7040); reservoir data"]
    rows = [(4448.0, 1.0, 2.0, "lock"), (6176.0, 3.0, 4.0, "extrap")]
    assert output_z_range(header, rows, 64.0) == (4384.0, 7008.0)


def test_explicit_output_range_takes_precedence() -> None:
    rows = [(10.0, 1.0, 2.0, "lock"), (20.0, 3.0, 4.0, "lock")]
    assert output_z_range([], rows, 2.0, 4.0, 30.0) == (4.0, 30.0)
