"""Fetch the pinned τ-bench text retail files and print TAU2_DATA_DIR."""

import tomllib
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
# SHA-256 of upstream files relative to data/tau2 at v1.0.1.
FILES = {
    "domains/retail/db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    "domains/retail/policy.md": "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467",
    "domains/retail/tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    "domains/retail/split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    "user_simulator/simulation_guidelines.md": "740a29dfa64d7bc08eea3bf7493575b914a63f744acbaf7f199ee07eddaf72d3",
    "user_simulator/simulation_guidelines_tools.md": "cbf3d8a4d8642fd04e559862f1afef55d7dd4e6a7e727ca49e239023c599de0c",
}


def main() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    revision = project["tool"]["uv"]["sources"]["tau2"]["rev"]
    base = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{revision}"
    data_dir = ROOT / ".cache" / "tau2" / revision / "data"
    for name, expected in FILES.items():
        path = data_dir / "tau2" / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(f"{base}/data/tau2/{name}", timeout=30) as response:
            content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name} at {revision}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(data_dir)


if __name__ == "__main__":
    main()
