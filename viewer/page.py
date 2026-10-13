"""data_<version>.json files -> roommates.html, the newest version first; a version with no events yet is left out."""
import json
from pathlib import Path

HERE = Path(__file__).parent
versions = [json.loads((HERE / f"data_{v}.json").read_text()) for v in ("town_couple", "town_strangers", "v2", "couple", "v1") if (HERE / f"data_{v}.json").exists()]
versions = [v for v in versions if any(r["items"] for r in v["runs"])]
blob = json.dumps({"versions": versions}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
(HERE / "roommates.html").write_text((HERE / "template.html").read_text().replace("/*DATA*/null", blob))
print("page:", [v["id"] for v in versions], len(blob), "bytes of data")
