import time
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal



start = time.perf_counter()

DATA_DIR = Path(__file__).resolve().parent
MEMBERS_PATH = DATA_DIR / "cluster_members.vot"
OUTPUT_PATH = DATA_DIR / "gaia_dr3_cluster.csv"

# Published source catalogue Li et al
SOURCE_URL = (
    "https://content.cld.iop.org/journals/1538-3881/170/5/288/"
    "revision1/ajae0cb6t4_mrt.txt"
)

df = pd.read_csv(
    SOURCE_URL,
    sep=r"\s+",
    skiprows=15, 
    names=["Name", "source_id", "RAdeg", "DEdeg", "Pmem"],
    dtype="string",
    keep_default_na=False,
)

# print(f"Loaded {len(df):,} rows in {time.perf_counter() - start:.2f} seconds")
# print(df.dtypes)
# print(df.head())

df = df.rename(columns={"Name": "Cluster", "source_id": "GaiaDR3", "Pmem": "Pmemb"})

df["Pmemb"] = pd.to_numeric(df["Pmemb"], errors="raise")

# print("=" * 80)
# print("\n")
# print(df.dtypes)
# print(df.head())


# filter out stars with Pmem < 0.90
df = df[df["Pmemb"] >= 0.90]

clusters = [
    "Melotte_20",
    "Melotte_22",
    # "Melotte_25",
    "NGC_2516",
    "NGC_2632",
    "NGC_2682",
    "NGC_3532",
    "NGC_6475",
    "NGC_6633",
    "NGC_752"
]

df = df[(df["Pmemb"] >= 0.90) & (df["Cluster"].isin(clusters))].copy()



df["GaiaDR3"] = df["GaiaDR3"].astype("Int64")

print(df["GaiaDR3"].iloc[0] == 238122233959247488)

df = df[[ "Cluster", "GaiaDR3", "Pmemb" ]]

# print("=" * 80)
# print("\n")

# print(clusters.dtypes)
# print(clusters.head())
# print(clusters.shape)
# print(clusters["GaiaDR3"].iloc[0] == 238122233959247488)






# convert membershpi table to VOTable format for Gaia query

from astropy.table import Table
from astroquery.utils.tap.core import TapPlus

# ESA's archive (gea.esac.esa.int) is unreachable (TimeoutError), so query the
# full Gaia DR3 mirror at ARI Heidelberg instead (same tables and columns).
Gaia = TapPlus(url="https://gaia.ari.uni-heidelberg.de/tap")

# 1. Prepare the membership table directly in memory; no intermediate CSV is needed.
members = df.copy()

members = members.rename(columns={
    "GaiaDR3": "source_id",
    "Cluster": "cluster_name",
    "Pmemb": "pmemb"
})

members = members[["source_id", "cluster_name", "pmemb"]].copy()

# 2. Gaia-IDs prüfen und exakt als Integer speichern
members["source_id"] = members["source_id"].astype("string").str.strip()

if not members["source_id"].str.fullmatch(r"[0-9]+").all():
    raise ValueError("Ungültige Gaia source_id gefunden.")

members["source_id"] = members["source_id"].astype("int64")
members["pmemb"] = pd.to_numeric(members["pmemb"])

if members["source_id"].duplicated().any():
    raise ValueError("Doppelte Gaia source_id gefunden.")

# 3. In ein Gaia-kompatibles VOTable-Format konvertieren
Table.from_pandas(members).write(
    MEMBERS_PATH,
    format="votable",
    overwrite=True
)

# print("Anzahl Sterne:", len(members))
# print("Anzahl Cluster:", members["cluster_name"].nunique())
# print(members.groupby("cluster_name").size())












# Query to Gaia DR3 database

query = """
SELECT
    -- Cluster membership
    m.source_id,
    m.cluster_name,
    m.pmemb,

    -- Position
    g.ra,
    g.dec,

    -- Astrometry
    g.parallax,
    g.parallax_error,
    -- Inputs for the parallax zero-point correction (dropped after use)
    g.nu_eff_used_in_astrometry,
    g.pseudocolour,
    g.ecl_lat,
    g.astrometric_params_solved,
    g.pmra,
    g.pmra_error,
    g.pmdec,
    g.pmdec_error,

    -- Photometry
    g.phot_g_mean_mag,
    g.phot_bp_mean_mag,
    g.phot_rp_mean_mag,
    g.bp_rp,

    -- Photometric uncertainties
    g.phot_g_mean_flux,
    g.phot_g_mean_flux_error,
    g.phot_bp_mean_flux,
    g.phot_bp_mean_flux_error,
    g.phot_rp_mean_flux,
    g.phot_rp_mean_flux_error,

    -- Radial velocity
    g.radial_velocity,
    g.radial_velocity_error,
    g.rv_nb_transits,
    g.rv_chisq_pvalue,

    -- Spectroscopic metallicity
    ap.mh_gspspec,
    ap.mh_gspspec_lower,
    ap.mh_gspspec_upper,

    -- Photometric metallicity
    ap.mh_gspphot,
    ap.mh_gspphot_lower,
    ap.mh_gspphot_upper,

    -- Extinction and reddening
    ap.ag_gspphot,
    ap.ebpminrp_gspphot,

    -- Quality indicators
    g.ruwe,
    g.phot_bp_rp_excess_factor,
    g.non_single_star

FROM tap_upload.members AS m

JOIN gaiadr3.gaia_source AS g
    ON m.source_id = g.source_id

LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap
    ON g.source_id = ap.source_id
"""

# Execute anonymously: no ESA login required
job = Gaia.launch_job_async(
    query,
    upload_resource=str(MEMBERS_PATH),
    upload_table_name="members",
    verbose=True
)

# Get query results
results = job.get_results()

# Validate returned Gaia IDs
returned_ids = set(map(int, results["source_id"]))
expected_ids = set(map(int, members["source_id"]))

missing_ids = expected_ids - returned_ids

print("\n")
print("#" * 80)

print("Returned stars:", len(results))
print("Missing IDs:", len(missing_ids))

results.sort(["cluster_name", "source_id"])


# Keep the Gaia result in memory. The raw Gaia CSV is intentionally not
# written, because the repository should contain only the compact final CSV.
data = results.to_pandas()

# Some Gaia columns arrive from Astropy as float32. Convert all floating-point
# columns to float64 before writing so their full available precision is kept.
float_columns = data.select_dtypes(include=["floating"]).columns
data[float_columns] = data[float_columns].astype("float64")

# Gaia DR3 parallax zero-point correction (Lindegren et al. 2021, A&A 649, A4)
# computed per star with the official package: pip install gaiadr3-zeropoint
# Only 5p (31) and 6p (95) astrometric solutions have a parallax.
from zero_point import zpt

zpt.load_tables()
zp_columns = [
    "phot_g_mean_mag",
    "nu_eff_used_in_astrometry",
    "pseudocolour",
    "ecl_lat",
    "astrometric_params_solved",
]
has_parallax = data["astrometric_params_solved"].isin([31, 95])
zero_point = zpt.get_zpt(
    *(data.loc[has_parallax, col].to_numpy(dtype="float64") for col in zp_columns)
)
data.loc[has_parallax, "parallax"] -= zero_point  # corrected = catalogue - zero point
data = data.drop(columns=zp_columns[1:])  # keep the CSV columns unchanged










# Keep only complete cases: every selected column must have a value.
complete_data = data.dropna(axis=0, how="any").copy()

complete_data.to_csv(
    OUTPUT_PATH,
    index=False,
    float_format="%.17g"
)

print("Complete rows:", len(complete_data))
print("Rows removed due to missing data:", len(data) - len(complete_data))

summary = data.groupby("cluster_name").agg(
    n_stars=("source_id", "count"),
    n_radial_velocity=("radial_velocity", "count"),
    n_metallicity_spec=("mh_gspspec", "count"),
    n_metallicity_phot=("mh_gspphot", "count")
)

print(summary)





# Compare the newly generated CSV with the original reference file.
reference_path = DATA_DIR / "gaia_dr3_cluster_original.csv"
new_path = OUTPUT_PATH

if not reference_path.exists():
    print(f"Comparison skipped: {reference_path} was not found.")
else:
    reference = pd.read_csv(reference_path)
    new = pd.read_csv(new_path)

    print("\nCSV comparison")
    print("Reference shape:", reference.shape)
    print("New shape:", new.shape)
    print("Same file size:", reference_path.stat().st_size == new_path.stat().st_size)

    try:
        assert_frame_equal(
            reference,
            new,
            check_dtype=True,
            check_exact=True,
        )
    except AssertionError as error:
        print("Exactly identical: NO")
        print("First reported difference:", str(error).splitlines()[0])
    else:
        print("Exactly identical: YES")
