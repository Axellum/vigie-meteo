"""Un fichier mosaïque radar HDF5 synthétique, avec les attributs du vrai fichier relevé le 18/11/2026."""

from __future__ import annotations

import h5py
import numpy as np

from app.radar_grid import METROPOLE, RadarArea

PROJDEF = b"+proj=stere +lat_0=90 +lon_0=0 +lat_ts=45 +ellps=WGS84 +x_0=619652.07 +y_0=5262818.34 +datum=WGS84 +units=m +no_defs"


def make_h5(
    data: np.ndarray | None = None,
    end: tuple[str, str] = ("20261118", "082500"),
    projdef: bytes = PROJDEF,
    quantity: bytes = b"ACRR",
    area: RadarArea = METROPOLE,
) -> bytes:
    """Les octets d'un fichier `LAME_D_EAU` à 500 m ; `data` vaut « sec partout » (0) par défaut."""
    image = np.zeros((area.rows, area.cols), dtype=np.uint16) if data is None else data
    f = h5py.File("mosaique.h5", "w", driver="core", backing_store=False)
    where = f.create_group("where")
    where.attrs["projdef"] = projdef
    where.attrs["xsize"] = area.cols
    where.attrs["ysize"] = area.rows
    where.attrs["xscale"] = 500.0
    where.attrs["yscale"] = 500.0
    what = f.create_group("dataset1/data1/what")
    what.attrs["quantity"] = quantity
    what.attrs["gain"] = 0.01
    what.attrs["offset"] = 0.0
    what.attrs["nodata"] = 65535.0
    what.attrs["undetect"] = 65534.0
    f["dataset1/data1"].create_dataset("data", data=image, compression="gzip")
    when = f.create_group("dataset1/what")
    when.attrs["enddate"] = end[0].encode()
    when.attrs["endtime"] = end[1].encode()
    f.flush()
    raw = f.id.get_file_image()
    f.close()
    return raw


# `where/projdef` des trois zones d'outre-mer, relevés dans les fichiers du 21/11/2026.
PROJDEFS = {
    "antilles": b"+proj=merc +lat_0=0 +lon_0=0 +lat_ts=15.501 +ellps=WGS84 +datum=WGS84 +x_0=7081535.14 +y_0=-1135674.47 ",
    "reunion": b"+proj=merc +lat_0=0 +lon_0=0 +lat_ts=-20.387 +ellps=WGS84 +datum=WGS84 +x_0=-5323837.27 +y_0=2681326.18 ",
    "new-caledonia": b"+proj=merc +lat_0=0 +lon_0=0 +lat_ts=-17 +ellps=WGS84 +datum=WGS84 +x_0=-17005787.17 +y_0=3001128.55 ",
}


# `where/projdef` du composite OPERA du 30/11/2026 (API Open Radar Data), et ses coins (`where/UL_lat`...).
OPERA_PROJDEF = b"+proj=laea +lat_0=55.0 +lon_0=10.0 +x_0=1950000.0 +y_0=-2100000.0 +units=m +ellps=WGS84"


def make_opera_h5(
    data: np.ndarray | None = None,
    end: tuple[str, str] = ("20261130", "093500"),
    projdef: bytes = OPERA_PROJDEF,
    quantity: bytes = b"DBZH",
    shape: tuple[int, int] = (4400, 3800),
) -> bytes:
    """Les octets d'un composite OPERA `DBZH` (attributs du vrai fichier) ; `data` vaut « rien de mesuré » partout par défaut.

    Réels de 32 bits ici (64 dans le vrai fichier) : le test reste léger, la lecture est la même."""
    image = np.full(shape, -8888000.0, dtype=np.float32) if data is None else data
    f = h5py.File("opera.h5", "w", driver="core", backing_store=False)
    f.attrs["Conventions"] = b"ODIM_H5/V2_4"
    f.create_group("what").attrs["object"] = b"COMP"
    where = f.create_group("where")
    where.attrs["projdef"] = projdef
    where.attrs["xsize"] = np.uint64(shape[1])
    where.attrs["ysize"] = np.uint64(shape[0])
    where.attrs["xscale"] = 1000.0
    where.attrs["yscale"] = 1000.0
    what = f.create_group("dataset1/data1/what")
    what.attrs["quantity"] = quantity
    what.attrs["gain"] = 1.0
    what.attrs["offset"] = 0.0
    what.attrs["nodata"] = -9999000.0
    what.attrs["undetect"] = -8888000.0
    f["dataset1/data1"].create_dataset("data", data=image, compression="gzip", chunks=(760, 880) if shape == (4400, 3800) else None)
    when = f.create_group("dataset1/what")
    when.attrs["product"] = b"MAX"
    when.attrs["startdate"] = end[0].encode()
    when.attrs["starttime"] = b"092501"
    when.attrs["enddate"] = end[0].encode()
    when.attrs["endtime"] = end[1].encode()
    f.flush()
    raw = f.id.get_file_image()
    f.close()
    return raw
