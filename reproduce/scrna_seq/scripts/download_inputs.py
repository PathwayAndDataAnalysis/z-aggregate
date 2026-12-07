from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
DATASETS = [
    "FrangiehIzar2021_RNA",
    "GasperiniShendure2019_lowMOI",
    "NadigOConner2024_hepg2",
    "NadigOConner2024_jurkat",
    "NormanWeissman2019_filtered",
    "PapalexiSatija2021_eccite_RNA",
    "ReplogleWeissman2022_K562_essential",
    "ReplogleWeissman2022_K562_gwps",
    "ReplogleWeissman2022_rpe1",
    "SunshineHein2023",
    "TianKampmann2021_CRISPRa",
    "TianKampmann2021_CRISPRi",
    "WesselsSatija2023",
]

ZENODO_RECORD = "https://zenodo.org/api/records/13350497"
CISTARGET_URL = "https://resources.aertslab.org/cistarget"
RANKING_URL = (
    f"{CISTARGET_URL}/databases/homo_sapiens/hg38/refseq_r80/mc_v10_clust/gene_based"
)
SCENIC_RESOURCES = [
    (
        "allTFs_hg38.txt",
        f"{CISTARGET_URL}/tf_lists/allTFs_hg38.txt",
        None,
    ),
    (
        "cistarget/motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl",
        f"{CISTARGET_URL}/motif2tf/motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl",
        None,
    ),
    (
        "cistarget/hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        f"{RANKING_URL}/hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        "sha1:60fe44626b5752d31bac611af6e813b1f53fa9be",
    ),
    (
        "cistarget/hg38_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        f"{RANKING_URL}/hg38_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        "sha1:d9d4e927b80b2b35344aec0a9fc0a82ae9d76759",
    ),
]


def download_file(url: str, path: Path, checksum: str | None = None) -> Path:
    path = Path(path)
    if path.is_file():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url}\n  -> {path}", flush=True)

    try:
        with urlopen(url, timeout=120) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)

        if temporary.stat().st_size == 0:
            raise ValueError(f"Empty download: {url}")

        if checksum is not None:
            algorithm, expected = checksum.split(":", 1)
            with temporary.open("rb") as downloaded:
                actual = hashlib.file_digest(downloaded, algorithm).hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {path.name}: {actual}")

        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

    return path


def ensure_datasets(names, directory: Path, *, download_missing: bool = True):
    paths = [Path(directory) / f"{name}.h5ad" for name in names]
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return paths
    if not download_missing:
        raise FileNotFoundError("Missing datasets:\n" + "\n".join(map(str, missing)))

    with urlopen(ZENODO_RECORD, timeout=120) as response:
        files = {item["key"]: item for item in json.load(response)["files"]}

    unknown = [path.name for path in missing if path.name not in files]
    if unknown:
        raise ValueError(f"Datasets absent from Zenodo record 13350497: {unknown}")

    for path in missing:
        entry = files[path.name]
        download_file(entry["links"]["self"], path, entry["checksum"])

    return paths


def download_datasets():
    ensure_datasets(DATASETS, ANALYSIS_DIR / "datasets")


def download_scenic_resources(directory: Path | None = None):
    directory = directory or ANALYSIS_DIR / "resources" / "scenic"
    for filename, url, checksum in SCENIC_RESOURCES:
        download_file(url, directory / filename, checksum)


if __name__ == "__main__":
    download_datasets()
    download_scenic_resources()
