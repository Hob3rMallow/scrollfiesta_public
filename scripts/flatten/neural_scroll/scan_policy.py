"""Verified acquisition and volume pairs for the native-resolution experiments.

The scan ID is the acquisition. The volume ID is a reconstruction of that
acquisition. These come from https://vesuviuschallenge.org/data_browser/<id>.
The voxel size of a loaded array is insufficient to establish either one.
"""

CATALOGUE = {
    "PHerc0139": ("20250720065842", "20250728140407", 9.362, "9.362um-1.2m-113keV"),
    "PHerc0257": ("20250720113058", "20250821151750", 9.362, "9.362um-1.2m-113keV"),
    "PHerc0358": ("20250719150703", "20250821151737", 9.362, "9.362um-1.2m-113keV"),
    "PHerc0175A": ("20250511125731", "20250521115057", 8.640, "8.640um-1.2m-116keV"),
}
HOST = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"


def require_native(scroll, scan, volume, level, microns, url):
    if scroll not in CATALOGUE:
        raise ValueError(("Verify native acquisition in the official catalogue", scroll))
    acq, vol, scale, suffix = CATALOGUE[scroll]
    expected = f"{HOST}{scroll}/volumes/{vol}-{suffix}-masked.zarr/0"
    if (
        str(scan) != acq
        or str(volume) != vol
        or type(level) is not int
        or level != 0
        or float(microns) != scale
        or str(url).removesuffix("/") != expected
    ):
        raise ValueError(("Expected native scanner data", scroll, acq, vol, scale, expected))
    return {"scroll": scroll, "scan": acq, "volume": vol, "level": 0, "microns": scale, "url": expected}
