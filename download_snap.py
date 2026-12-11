"""Download the nine public SNAP inputs; retain URLs and SHA-256 hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
from scipy.io import mmread

from bayes_snap import DATASETS

MIRRORS = {
    "ca-AstroPh": ("FaculdadeDescomplica/network-science", "ca-AstroPh.txt.gz"),
    "ca-CondMat": ("vickywang8/CS6850_Reaction", "ca-CondMat.txt"),
    "ca-GrQc": ("kpelechrinis/powerhop", "CA-GrQc.txt"),
    "ca-HepTh": ("kpelechrinis/powerhop", "ca-HepTh.txt"),
    "email-Enron": ("jdwilson4/Network-Analysis-I", "email-Enron.txt"),
    "soc-Epinions1": ("easy-graph/easygraph_benchmark_20230501", "soc-Epinions1"),
    "wiki-Vote": ("easy-graph/easygraph_benchmark_20230501", "wiki-Vote.txt"),
    "p2p-Gnutella04": ("easy-graph/easygraph_benchmark_20230501", "p2p-Gnutella04"),
}
TREES = {}


def github_url(name):
    repo, filename = MIRRORS[name]
    if repo not in TREES:
        with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1", timeout=30) as r:
            TREES[repo] = json.load(r)
    tree = TREES[repo]
    matches = [e["path"] for e in tree["tree"] if e["type"] == "blob" and filename.lower() in Path(e["path"]).name.lower()]
    if not matches:
        raise ValueError(f"No mirror file for {name} in {repo}; files: {[e['path'] for e in tree['tree'] if e['type'] == 'blob'][:100]}")
    matches.sort(key=lambda p: (Path(p).name.lower() != filename.lower(), len(p)))
    path = urllib.request.quote(matches[0])
    return f"https://raw.githubusercontent.com/{repo}/{tree['sha']}/{path}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", choices=["snap", "snap-http", "suitesparse", "github"], default="snap")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        urls = ["http://snap.stanford.edu/data/ca-AstroPh.txt.gz",
                "http://sparse-files.engr.tamu.edu/MM/SNAP/ca-AstroPh.tar.gz",
                "https://raw.githubusercontent.com/FaculdadeDescomplica/network-science/master/ca-AstroPh.txt.gz",
                "https://suitesparse-collection-website.herokuapp.com/MM/SNAP/ca-AstroPh.tar.gz"]
        def probe(url):
            try:
                with urllib.request.urlopen(url, timeout=12) as r:
                    return url, r.status, r.read(10).hex()
            except Exception as error:
                return url, str(error)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(probe, urls):
                print(result, flush=True)
        return
    root = Path(__file__).resolve().parents[1]
    dest = root / "data" / "snap"
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"
    existing = {r["dataset"]: r for r in json.loads(manifest_path.read_text())} if manifest_path.exists() else {}
    manifest = []
    for name in DATASETS:
        url = (f"https://sparse-files.engr.tamu.edu/MM/SNAP/{name}.tar.gz"
               if args.mirror == "suitesparse" and name != "facebook_combined"
               else f"{'http' if args.mirror == 'snap-http' else 'https'}://snap.stanford.edu/data/{name}.txt.gz")
        path = dest / f"{name}.txt.gz"
        if not path.exists():
            saved_url = existing.get(name, {}).get("url", "")
            if saved_url.startswith(("http://", "https://")):
                url = saved_url
            elif args.mirror == "github":
                url = github_url(name)
            print(f"Downloading {name}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "Academic graph experiment"})
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read()
            if payload.startswith(b"version https://git-lfs.github.com/spec"):
                url = url.replace("https://raw.githubusercontent.com/", "https://media.githubusercontent.com/media/")
                with urllib.request.urlopen(url, timeout=30) as response:
                    payload = response.read()
            if "githubusercontent.com/" in url and not payload.startswith(b"\x1f\x8b"):
                if payload.lstrip().startswith((b"<", b"version ")):
                    raise ValueError(f"Unexpected mirror content from {url}")
                payload = gzip.compress(payload, mtime=0)
            if not payload.startswith(b"\x1f\x8b"):
                raise ValueError(f"Expected gzip data from {url}")
            if url.endswith(".tar.gz"):
                archive_path = dest / f"{name}.tar.gz"
                archive_path.write_bytes(payload)
                with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
                    member = next(x for x in archive.getmembers() if x.name.endswith(f"/{name}.mtx"))
                    matrix = mmread(io.BytesIO(archive.extractfile(member).read())).tocoo()
                valid = matrix.data != 0
                lines = io.StringIO()
                lines.write(f"# SNAP/{name} from SuiteSparse Matrix Collection; zero-based matrix indices\n")
                np.savetxt(lines, np.column_stack((matrix.row[valid], matrix.col[valid])), fmt="%d", delimiter="\t")
                path.write_bytes(gzip.compress(lines.getvalue().encode(), mtime=0))
                existing[name] = {"dataset": name, "url": url,
                                  "archive_sha256": hashlib.sha256(payload).hexdigest(),
                                  "conversion": "Matrix Market nonzero coordinates to zero-based edge list"}
            else:
                path.write_bytes(payload)
                existing[name] = {"dataset": name, "url": url}
        record = existing.get(name, {"dataset": name, "url": f"https://snap.stanford.edu/data/{name}.txt.gz",
                                     "acquisition": "pre-existing local SNAP file"})
        record.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest.append(record)
        print(f"Ready: {name}", flush=True)
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
