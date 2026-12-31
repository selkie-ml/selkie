"""Check the public contribution contract and exercise the privileged workflow offline."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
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
        heading = "## How to sign" if name == "CLA.md" else "## Sign the Contributor License Agreement"
        signing = documents[name].split(heading, 1)[1]
        assert "To sign as an individual" in signing
        assert PHRASE in signing
        assert "a space and `on behalf of <Entity Legal Name>` on the same line" in signing
        assert "replacing `<Entity Legal Name>` with the entity’s full legal name." in signing
        assert "Only an individual with authority to bind an entity may sign for it." in signing
        assert (
            "Use plain text with single spaces and no surrounding quotes or extra lines. "
            "The workflow accepts names of 2–160 characters with at least two letters or numbers"
        ) in signing
        assert "`@` signs" in signing
        assert (
            "The public `cla-signatures` branch records the signer’s GitHub ID and login, signing "
            "capacity, named entity (if any), pull request number, comment ID and URL, workflow run "
            "ID, comment timestamp, accepted signing phrase, and the path, base commit SHA, Git "
            "blob ID, and SHA-256 hash of this version of `CLA.md`."
        ) in signing
    guide = documents["CONTRIBUTING.md"]
    assert "](CLA.md)" in guide
    assert "grant Solomon Matthews and the Maintainer’s successors and assigns rights" in guide
    assert "Individuals, employees and contractors sign the same CLA without changes." in guide
    assert "Obtain permission for commercial relicensing from any employer or client" in guide
    assert (
        "If an employer, client, or other party holds copyright in your contribution or "
        "patent claims necessarily infringed by it, sign on behalf of and bind that entity "
        "or obtain its authorization to grant both the copyright and patent licenses "
        "under all terms of the CLA."
    ) in guide
    assert "Each trailer must identify a real GitHub account. Omit unlinked AI-tool trailers." in guide
    assert "or one Han ideograph or Hangul syllable." in guide
    assert "Balanced parentheses such as `(NZ)`, `(주)` and `（株）` are allowed." in guide
    assert "Pushing a change to `CLA.md` rechecks open pull requests targeting that branch." in guide
    assert "open pull requests share a head commit, all must pass" in guide
    assert (
        "If your employer, client, or authority changes, make sure future contributions remain "
        "authorized. If the party granting rights changes, sign again in that capacity before "
        "submitting further contributions."
    ) in guide
    assert "Identify any third-party material, its source and all known licenses, notices and restrictions." in guide
    assert "Include patent and trademark restrictions. Preserve existing copyright, license, and attribution notices." in guide
    assert "The check verifies signatures by account." in guide
    assert "post `recheck` to keep your existing signature for the current CLA." in guide
    assert (
        "Do not include third-party material you cannot license under the CLA "
        "without the Maintainer’s prior written approval."
    ) in guide
    assert "The GitHub API limits this check to 250 commits per pull request." in guide
    assert "Pull requests over 250 commits cannot be verified automatically. Please split them." in guide


@pytest.mark.parametrize("name", ["CLA.md", "CONTRIBUTING.md", ".github/workflows/cla.yml"])
def test_cla_contact_scope(name):
    document = (ROOT / name).read_text()
    normalized = " ".join(document.split()).casefold()
    for excluded in ("corporate cla", "questions", "record inquiries", "entity authorization"):
        assert excluded not in normalized

    email = "smat@selkie-ml.org"
    if name == ".github/workflows/cla.yml":
        assert email not in normalized
        assert "inquiries" not in normalized
        return
    assert normalized.count(email) == 2  # Link text and mailto target only.
    assert normalized.count("inquiries") == 1
    closing = document.rstrip().rsplit("\n\n", 1)[-1]
    contact = f"Selkie commercial licensing inquiries go to [{email}](mailto:{email})"
    if name == "CLA.md":
        contact = (f"Notices under this agreement and {contact} or any replacement notice "
                   "address published in Selkie’s repository")
    assert closing == contact + "."


def test_cla_license_scope():
    cla = " ".join((ROOT / "CLA.md").read_text().split())
    for excluded in ("except as provided below", "terminat", "litigation", "patent exhaustion"):
        assert excluded not in cla.casefold()

    assert (
        "“You” means the individual signing in an individual capacity, or the named legal "
        "entity when an authorized signer signs on its behalf."
    ) in cla
    assert "This includes work you submitted in pull requests open when you sign or later reopened for inclusion." in cla
    assert "Material clearly marked in writing as excluded" not in cla
    assert "You keep your copyright. This agreement does not assign copyright." in cla
    copyright_license = cla.split("## Copyright license ")[1].split("##")[0]
    assert "in source or object form" not in copyright_license
    assert (
        "You grant the Maintainer and the Maintainer’s successors and assigns a perpetual, "
        "worldwide, non-exclusive, no-charge, royalty-free, irrevocable and transferable copyright "
        "license, with the right to grant sublicenses through multiple tiers, to reproduce, prepare "
        "derivative works of, publicly display, publicly perform, and distribute your Contributions "
        "and derivative works of them. The Maintainer and the Maintainer’s successors and assigns "
        "may exercise these rights under Apache-2.0 or any other license terms, including open-source, "
        "commercial or proprietary terms. A sublicensee receives rights under this agreement only "
        "to the extent granted through an authorized sublicense."
    ) in copyright_license
    assert (
        "To the maximum extent permitted by law, you waive and agree not to assert "
        "(and, when signing for an entity, represent that you are authorized to waive "
        "or ensure individual authors will not assert) any moral "
        "rights in your Contributions against the Maintainer, the Maintainer’s successors and "
        "assigns, or their direct or indirect licensees."
    ) in copyright_license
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
        "This grant applies only to patent claims you have the right or authority to license, now or in the "
        "future, that are necessarily infringed by your Contribution as submitted, alone or in "
        "combination with the Work as it existed when you submitted that Contribution. "
        "No additional patent claims become licensed solely because of later modifications or combinations."
    ) in patent
    assert (
        b"Ordinary compilation and execution of your Contribution or the Work in its intended\n"
        b"operating environment count as use of that code itself and do not expand the patent\n"
        b"claims licensed here or grant rights in hardware or software independently of\n"
        b"its use to compile or execute the Contribution or Work.\n"
    ) in (ROOT / "CLA.md").read_bytes().split(b"## Patent license")[1].split(b"##")[0]


def test_cla_assignment_provenance_and_public_record():
    cla = " ".join((ROOT / "CLA.md").read_text().split())
    for protection in (
        "The Maintainer may assign this agreement and the rights and licenses under it, in whole "
        "or in part, to a successor, an acquiring entity, or an entity formed or designated to "
        "develop, distribute, or commercially license Selkie or products incorporating Selkie "
        "without your further consent.",
        "Following assignment, “Maintainer” includes the assignee to the extent assigned.",
        "Except for rights expressly granted under the Apache License 2.0, nothing in this agreement "
        "grants rights in any patents, copyrights, trade secrets, or other intellectual property of "
        "Solomon Matthews, the Maintainer, or any affiliate of either.",
        "Review, acceptance, incorporation, or removal of a Contribution creates no implied license, "
        "waiver, or estoppel.",
        "These grants are in addition to and do not restrict rights independently granted under "
        "the Apache License 2.0.",
        "The Maintainer has no obligation to accept, include, or distribute any Contribution.",
        "If an employer, client, or other party holds copyright in a Contribution or "
        "patent claims necessarily infringed by it, the signer must either sign on "
        "behalf of and bind that entity or have authorization from the rights holder "
        "to grant both the copyright and patent licenses under all terms of this agreement.",
        "An individual signing on behalf of an entity represents that they have authority to bind it.",
        "If the signer’s employer, client, or authority changes, the signer must ensure that future "
        "Contributions remain authorized. If the party granting rights changes, the signer must "
        "sign again in that capacity before submitting further Contributions.",
        "To your actual knowledge, without any duty to conduct a patent search, you are not "
        "submitting material that infringes any patent without authorization.",
        "Clearly identify any third-party material, its source, and all known licenses, notices, "
        "and restrictions, including patent and trademark restrictions.",
        "Preserve existing copyright, license, and attribution notices.",
        "Do not include third-party material you cannot license under this agreement without "
        "the Maintainer’s prior written approval.",
        "Approved third-party material that you cannot license under this agreement remains "
        "governed by its disclosed terms and is excluded from the license grants and the originality "
        "and authority representations above, except for your own authorized modifications.",
        "Notify the Maintainer promptly at the notice address below if you learn of facts that make any "
        "representation in this agreement materially inaccurate.",
        "If any provision of this agreement is unenforceable, the remaining provisions remain in full effect.",
        "Failure to enforce a provision does not waive later enforcement.",
    ):
        assert protection in cla
    signing = cla.split("## How to sign ")[1]
    assert "If the CLA text or signing phrase changes, sign again." in signing
    assert "We retain this public record for licensing compliance and provenance." in signing


def test_cla_workflow_script():
    workflow = WORKFLOW.read_text()
    assert "const maintainerId = 67500255" in workflow
    assert "const branch = 'cla-signatures'" in workflow
    assert f"const phrase = '{PHRASE}'" in workflow
    assert "const entityPrefix = phrase + ' on behalf of '" in workflow
    assert "${{" not in workflow
    assert "actions/checkout" not in workflow
    assert re.findall(r"\buses: (\S+)", workflow) == [
        "actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3"
    ]


def _missing_dependency(name):
    message = f"{name} is required for CLA workflow tests"
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        pytest.fail(message)
    pytest.skip(message)


def _workflow_yaml():
    try:
        return pytest.importorskip("yaml")
    except pytest.skip.Exception:
        _missing_dependency("PyYAML")


def _workflow_node():
    return shutil.which("node") or _missing_dependency("Node.js")


@pytest.mark.parametrize("flag", ["CI", "GITHUB_ACTIONS", None])
def test_cla_missing_dependencies_fail_in_ci(monkeypatch, flag):
    for name in ("CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    if flag:
        monkeypatch.setenv(flag, "1" if flag == "CI" else "true")
    monkeypatch.setitem(sys.modules, "yaml", None)
    monkeypatch.setattr(shutil, "which", lambda command: None)
    outcome = pytest.fail.Exception if flag else pytest.skip.Exception
    with pytest.raises(outcome, match="PyYAML"):
        _workflow_yaml()
    with pytest.raises(outcome, match="Node.js"):
        _workflow_node()


def test_cla_workflow_structure():
    yaml = _workflow_yaml()

    class StrictLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            mapping = super().construct_mapping(node, deep=deep)
            assert len(mapping) == len(node.value), "duplicate YAML key"
            return mapping

    source = WORKFLOW.read_text()
    workflow = yaml.load(source, Loader=StrictLoader)
    assert workflow["on"] == {
        "push": {"paths": ["CLA.md"]},
        "pull_request_target": {"types": ["opened", "reopened", "synchronize", "edited"]},
        "issue_comment": {"types": ["created"]},
    }
    assert workflow["permissions"] == {}
    assert list(workflow["jobs"]) == ["cla"]
    job = workflow["jobs"]["cla"]
    assert job["permissions"] == {
        "contents": "write", "pull-requests": "write", "issues": "write", "statuses": "write",
    }
    assert job["concurrency"] == {
        "group": "cla-signatures", "cancel-in-progress": False, "queue": "max",
    }
    assert job["runs-on"] == "ubuntu-latest"
    assert "(github.event_name == 'push' && github.ref != 'refs/heads/cla-signatures') ||" in job["if"]
    assert "github.event.issue.pull_request" in job["if"]
    assert "github.event.issue.state == 'open'" in job["if"]
    assert "github.event.comment.user.type == 'User'" in job["if"]
    assert "github.event.action != 'edited' || github.event.changes.base != null" in job["if"]
    for command in (PHRASE, "recheck"):
        assert f"startsWith(github.event.comment.body, '{command}')" in job["if"]
    step, = job["steps"]
    assert set(step) == {"uses", "with"}
    assert re.fullmatch(r"actions/github-script@[0-9a-f]{40}", step["uses"])
    # The Node harness reads the final literal block directly, even without PyYAML.
    assert step["with"] == {"script": dedent(source.split("script: |\n")[1])}


def test_cla_workflow_events():
    subprocess.run([_workflow_node(), "--test", ".github/tests/cla.test.mjs"], cwd=ROOT,
                   check=True, timeout=60)
