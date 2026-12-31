"""Check the public contribution contract and exercise the privileged workflow offline."""
from pathlib import Path
import re
import shutil
import subprocess
from textwrap import dedent

import pytest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/cla.yml"
PHRASE = "I have read the CLA Document and I hereby sign the CLA"


def _installed_without_workflow(root):
    return (
        not (root / ".github/workflows/cla.yml").is_file()
        and not (root / "pyproject.toml").is_file()
        and not (root / ".git").exists()
        and any(root.glob("selkie-*.dist-info"))
    )


pytestmark = pytest.mark.skipif(
    _installed_without_workflow(ROOT),
    reason="Repository CLA files are not included in installed packages",
)


def test_cla_skip_only_for_installed_package(tmp_path):
    assert not _installed_without_workflow(tmp_path)
    (tmp_path / "selkie-0.1.0.dist-info").mkdir()
    assert _installed_without_workflow(tmp_path)
    for marker in ("pyproject.toml", ".git", ".github/workflows/cla.yml"):
        path = tmp_path / marker
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        assert not _installed_without_workflow(tmp_path)
        path.unlink()


def test_cla_documents_and_signing_command():
    footer = (ROOT / "README.md").read_text().split("## Contributing\n", 1)[1]
    assert "Copyright 2026 Solomon Matthews." in footer
    assert "[Apache-2.0](LICENSE)" in footer
    documents = {}
    for name in ("CLA.md", "CONTRIBUTING.md"):
        document = (ROOT / name).read_text()
        documents[name] = " ".join(document.split())
        assert f"]({name})" in footer
        assert "](LICENSE)" in document
        assert "recipients" not in documents[name].casefold()
        assert "legal entities designated by the Maintainer" not in documents[name]
        assert "name it in the pull request" not in documents[name].casefold()
        assert "Solomon Matthews" in document
        assert "Apache-2.0" in document
        assert "cla-signatures" in document
        assert document.count(PHRASE) == 1
    guide = documents["CONTRIBUTING.md"]
    assert "](CLA.md)" in guide
    assert "grant Solomon Matthews and the Maintainer’s successors and assigns rights" in guide
    assert "Individuals, employees and contractors sign the same CLA without changes." in guide
    assert "Obtain permission for commercial relicensing from any employer or client" in guide
    assert (
        "If your employer, client or authority changes after signing, make sure future "
        "pull requests remain authorized before submitting them."
    ) in guide
    assert "Identify any third-party material, its source and all known licenses, notices and restrictions." in guide
    assert (
        "Do not include third-party material you cannot license under the CLA "
        "without the Maintainer’s prior written approval."
    ) in guide
    assert "The GitHub API limits this check to 250 commits per pull request." in guide
    assert "Pull requests over 250 commits cannot be verified automatically. Please split them." in guide


@pytest.mark.parametrize("name, prefix", [
    ("CLA.md", "Notices under this agreement and "),
    ("CONTRIBUTING.md", ""),
])
def test_cla_contact_scope(name, prefix):
    document = (ROOT / name).read_text()
    normalized = " ".join(document.split()).casefold()
    for excluded in ("corporate cla", "cla questions", "record inquiries", "entity authorization"):
        assert excluded not in normalized
    if name == "CLA.md":
        assert "questions" not in normalized

    email = "smat@selkie-ml.org"
    assert normalized.count(email) == 2  # Link text and mailto target only.
    closing = document.rstrip().rsplit("\n\n", 1)[-1]
    assert " ".join(closing.split()) == (
        f"{prefix}Selkie commercial licensing inquiries go to [{email}](mailto:{email})."
    )


def test_cla_license_scope():
    cla = " ".join((ROOT / "CLA.md").read_text().split())
    for excluded in ("except as provided below", "terminat", "litigation", "patent exhaustion"):
        assert excluded not in cla.casefold()

    assert "This includes work you submitted in pull requests open when you sign." in cla
    assert "Material clearly marked in writing as excluded at or before submission is outside this agreement." in cla
    assert "You keep your copyright. This agreement does not assign copyright." in cla
    assert "You grant the Maintainer and the Maintainer’s successors and assigns" in cla.split("## Patent license")[0]
    assert "The Maintainer and the Maintainer’s successors and assigns may exercise" in cla
    assert "including open-source, commercial or proprietary terms." in cla
    patent = cla.split("## Patent license ")[1].split("##")[0]
    assert "their direct and indirect sublicensees" not in patent.casefold()
    assert (
        "You grant the Maintainer and the Maintainer’s successors and assigns a perpetual, "
        "worldwide, non-exclusive, no-charge, royalty-free, irrevocable and transferable patent "
        "license, with the right to grant sublicenses through multiple tiers, to make, have made, "
        "use, offer to sell, sell, import and otherwise transfer your Contribution, the Work, "
        "and modifications and derivative works of either, including as components of other "
        "products and services. A sublicensee receives rights under this agreement only to the "
        "extent granted through an authorized sublicense."
    ) in patent
    assert (
        "This grant applies only to patent claims you have the right to license, now or in the "
        "future, that are necessarily infringed by your Contribution as submitted, alone or in "
        "combination with the Work as it existed when you submitted that Contribution. "
        "No additional patent claims become licensed solely because of later modifications or combinations."
    ) in patent
    assert (
        "Ordinary compilation and execution of your Contribution or the Work in its intended "
        "operating environment count as use of that code itself and do not expand the patent "
        "claims licensed here or grant rights in independent hardware or software."
    ) in patent


def test_cla_assignment_provenance_and_public_record():
    cla = " ".join((ROOT / "CLA.md").read_text().split())
    for protection in (
        "The Maintainer may assign this agreement and the rights and licenses under it, in whole "
        "or in part, to a successor, an acquiring entity, or an entity formed or designated to "
        "develop, distribute, or commercially license Selkie or products incorporating Selkie "
        "without your further consent.",
        "Following assignment, “Maintainer” includes the assignee to the extent assigned.",
        "Nothing in this agreement grants rights in the Maintainer’s or any affiliate’s patents, "
        "copyrights, trade secrets, or other intellectual property.",
        "Review, acceptance, incorporation, or removal of a Contribution creates no implied license, "
        "waiver, or estoppel.",
        "These grants are in addition to and do not restrict rights independently granted under "
        "the Apache License 2.0.",
        "If signing on behalf of an entity, you represent that you have authority to bind it.",
        "If your employer, client or authority changes after signing, ensure your future "
        "Contributions remain authorized under this agreement before submitting them.",
        "To your actual knowledge, without any duty to conduct a patent search, you are not "
        "submitting material that infringes any patent without authorization.",
        "Clearly identify any third-party material, its source and all known licenses, notices and restrictions.",
        "Do not include third-party material you cannot license under this agreement without "
        "the Maintainer’s prior written approval.",
        "Approved third-party material that you cannot license under this agreement remains "
        "governed by its disclosed license and is excluded from your ownership and "
        "licensing-authority grants and representations above, except for your own modifications.",
        "Notify the Maintainer promptly at the email below if you learn of facts that make any "
        "representation in this agreement materially inaccurate.",
        "If any provision of this agreement is unenforceable, the remaining provisions remain in full effect.",
    ):
        assert protection in cla
    signing = cla.split("## How to sign ")[1]
    assert (
        "The public `cla-signatures` branch records your GitHub ID and login, pull request, comment, "
        "workflow run ID, timestamp, accepted signing phrase, and the base commit SHA, Git blob ID, "
        "and SHA-256 hash of this version of `CLA.md`."
    ) in signing
    assert "We retain this public record for licensing compliance and provenance." in signing


def test_cla_workflow_script():
    workflow = WORKFLOW.read_text()
    assert "const maintainerId = 67500255" in workflow
    assert "const branch = 'cla-signatures'" in workflow
    assert f"const phrase = '{PHRASE}'" in workflow
    assert "${{" not in workflow
    assert "actions/checkout" not in workflow
    assert re.findall(r"\buses: (\S+)", workflow) == [
        "actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3"
    ]


def test_cla_workflow_structure():
    yaml = pytest.importorskip("yaml")

    class StrictLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            mapping = super().construct_mapping(node, deep=deep)
            assert len(mapping) == len(node.value), "duplicate YAML key"
            return mapping

    source = WORKFLOW.read_text()
    workflow = yaml.load(source, Loader=StrictLoader)
    assert workflow["on"] == {
        "pull_request_target": {"types": ["opened", "reopened", "synchronize", "edited"]},
        "issue_comment": {"types": ["created"]},
    }
    assert workflow["permissions"] == {}
    assert list(workflow["jobs"]) == ["cla"]
    job = workflow["jobs"]["cla"]
    assert job["permissions"] == {
        "contents": "write", "pull-requests": "read", "issues": "write", "statuses": "write",
    }
    assert job["concurrency"] == {
        "group": "cla-signatures", "cancel-in-progress": False, "queue": "max",
    }
    assert job["runs-on"] == "ubuntu-latest"
    assert "github.event.issue.pull_request" in job["if"]
    assert "github.event.issue.state == 'open'" in job["if"]
    assert "github.event.comment.user.type == 'User'" in job["if"]
    assert "github.event.action != 'edited' || github.event.changes.base != null" in job["if"]
    assert PHRASE in job["if"] and "recheck" in job["if"]
    step, = job["steps"]
    assert set(step) == {"uses", "with"}
    assert re.fullmatch(r"actions/github-script@[0-9a-f]{40}", step["uses"])
    # The Node harness reads the final literal block directly, even without PyYAML.
    assert step["with"] == {"script": dedent(source.split("script: |\n")[1])}


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is required for the GitHub API mocks")
def test_cla_workflow_events():
    subprocess.run(["node", "--test", ".github/tests/cla.test.mjs"], cwd=ROOT,
                   check=True, timeout=60)
