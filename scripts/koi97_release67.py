"""Read-only verification of the collaborator ZIP against the frozen 69-KOI release."""

import argparse, hashlib, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from inventory import koi
from koi97_robust import OUT
from koi97_expanded import save_json


def check(archive):
    catalog = OUT.parents[1] / "data/catalog/release67"
    catalog.mkdir(exist_ok=True)
    oldfile = OUT.parents[1] / "Kepler_69KOI_transit_segments.fits"

    def digest(b):
        return hashlib.sha256(b).hexdigest()

    with zipfile.ZipFile(archive) as z, fits.open(oldfile) as old:
        products = {
            name: digest(z.read(name))
            for name in z.namelist()
            if not name.endswith(".DS_Store")
        }

        def opened(key):
            return fits.open(io.BytesIO(z.read(next(f for f in products if key in f))))

        manifest = []
        with opened("67KOI_transit") as current, opened("2KOI_separate") as separate:
            verification = []
            for role, h in (("primary", current), ("reserved", separate)):
                for t in h["TARGETS"].data:
                    manifest.append(
                        dict(
                            koi=koi(t["KOI"].removeprefix("KOI-")),
                            kic=int(t["KIC"]),
                            sample=role,
                            group=t["SAMPLE"],
                            cadence=t["USE_CADENCE"],
                            used=int(t["NSEG_USED"]),
                            rows=len(h[t["KOI"]].data),
                            fits_paper_logrho=t["PAPER_LOG10RHO"],
                            fits_paper_b=t["PAPER_B"],
                            fits_paper_ror=t["PAPER_ROR"],
                        )
                    )
            for ext in ("TARGETS", "SEGMENTS", "KOI-97.01"):
                a, b = old[ext], current[ext]

                def values(h, col):
                    data = h.data
                    if ext != "KOI-97.01":
                        data = data[data["KOI"] == "KOI-97.01"]
                    return data[col]

                for col in sorted(set(a.columns.names) | set(b.columns.names)):
                    same = False
                    if col in a.columns.names and col in b.columns.names:
                        u, v = values(a, col), values(b, col)
                        same = (
                            np.array_equal(u, v, equal_nan=True)
                            if u.dtype.kind in "fc"
                            else np.array_equal(u, v)
                        )
                        same = same and a.columns[col].unit == b.columns[col].unit
                    result = dict(hdu=ext, column=col, identical=same)
                    if not same and ext == "TARGETS":
                        result.update(
                            previous=str(values(a, col)[0])
                            if col in a.columns.names
                            else "(absent)",
                            current=str(values(b, col)[0])
                            if col in b.columns.names
                            else "(absent)",
                        )
                    verification.append(result)
            check = pd.DataFrame(verification)
            check.to_csv(catalog / "koi97_column_verification.csv", index=False)
        d = pd.DataFrame(manifest)
        with opened("4KOI_asteroseismic") as h:
            seismic = {
                (koi(t["KOI"].removeprefix("KOI-")), int(t["KIC"]))
                for t in h["TARGETS"].data
            }
        external = pd.read_csv(
            io.BytesIO(z.read(next(n for n in products if n.endswith(".csv")))),
            dtype={"dr3_source_id": "string"},
        )
        external["koi"] = external.KOI.str.removeprefix("KOI-").map(koi)
        external["kic"] = external.KIC.astype(int)
        external["gaia_dr3_density_available"] = pd.to_numeric(
            external.iso_rho, errors="coerce"
        ).notna()
        d["seismic_benchmark"] = [(k, h) in seismic for k, h in zip(d.koi, d.kic)]
        d = d.merge(
            external[["koi", "kic", "SUBSET", "SEISMIC", "gaia_dr3_density_available"]],
            on=["koi", "kic"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        assert (d._merge == "both").all() and (
            d.seismic_benchmark == d.SEISMIC.astype(bool)
        ).all()
        assert ((d.SUBSET == "ML_67") == (d["sample"] == "primary")).all()
        d = d.drop(columns=["_merge", "SEISMIC"])
        oldaudit = pd.read_csv(OUT.parent / "koi97_prior_audit/pilot_box_audit.csv")
        audit = d.merge(
            oldaudit.drop(columns="group"),
            on=["koi", "kic"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        assert (audit["_merge"] == "both").all()
        d.to_csv(catalog / "manifest.csv", index=False)
        primary = audit.query("sample=='primary'").drop(columns="_merge")
        for src, col in (
            ("b", "fits_paper_b"),
            ("Rp/R*", "fits_paper_ror"),
            ("log10rhostar[kg/m^3]", "fits_paper_logrho"),
        ):
            primary[col + "_matches_published"] = np.isclose(
                primary[src], primary[col], rtol=1e-6, atol=1e-8, equal_nan=True
            )
        primary.to_csv(catalog / "prior_coverage.csv", index=False)
        outside = primary.filter(like="_outside")
        save_json(
            catalog / "release.json",
            dict(
                archive=archive.name,
                archive_sha256=digest(archive.read_bytes()),
                previous_sha256=digest(oldfile.read_bytes()),
                members=products,
                gaia_rows=len(external),
                gaia_iso_rho_available=int(d.gaia_dr3_density_available.sum()),
                seismic=sorted(k for k, _ in seismic),
                primary=len(primary),
                hosts=primary.kic.nunique(),
                reserved=d.query("sample=='reserved'").koi.tolist(),
                outside=outside.sum().to_dict(),
                any_outside=outside.any(axis=1).sum(),
                hosts_outside=primary[outside.any(axis=1)].kic.nunique(),
                differences=check[~check.identical].to_dict("records"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    check(p.parse_args().archive)
