"""The CLI drives the same service layer: import with a manifest, inspect, ACL changes, --user."""

import json
import shutil

from scirag.cli import main
from scirag.config import PROJECT_ROOT


def test_cli_manifest_import_acl_and_user_scoped_search(settings, tmp_path, capsys):
    root = tmp_path / "enterprise"
    shutil.copytree(PROJECT_ROOT / "data" / "enterprise", root)
    assert main(["import", str(root), "--manifest", str(root / "manifest.yaml")]) == 0
    out = capsys.readouterr().out
    assert out.count(": indexed v1") == 17 and "created user alice" in out

    assert main(["import", str(root), "--manifest", str(root / "manifest.yaml")]) == 0
    assert capsys.readouterr().out.count(": skipped") == 17

    doc = "doc:hr/compensation-bands-2026.md"
    assert main(["inspect", doc]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["acl"] == ["group:finance", "group:hr"] and info["content_hash"].startswith("sha256:")
    assert info["vectors"] == info["n_chunks"] and info["history"][0]["outcome"] == "indexed"

    def hits(user):
        main(["search", "salary band for L5 engineers", "--mode", "sparse", "--top-k", "10",
              "--json", "--user", user])
        return {h["paper_id"] for h in json.loads(capsys.readouterr().out)["hits"]}

    assert doc in hits("carol") and doc not in hits("alice")
    assert main(["acl", "revoke", doc, "group:finance"]) == 0
    capsys.readouterr()
    assert doc not in hits("carol")
    assert main(["inspect", doc, "--user", "alice"]) == 2  # not visible -> "unknown document"
    assert main(["reconcile"]) == 0
    assert json.loads(capsys.readouterr().out)["consistent"]
