"""
Tests for skill export and import functionality.
"""

import os
import pytest
import mlflow
from mlflow_migration.skill.export_skill import export_skill
from mlflow_migration.skill.import_skill import import_skill
from mlflow_migration.bulk.export_skills import export_skills
from mlflow_migration.bulk.import_skills import import_skills
from mlflow_migration.common.io_utils import read_file_mlflow
from mlflow_migration.common.skill_utils import (
    delete_skill,
    parse_skill_identity,
    search_all_skill_versions,
    skill_dir_name,
)
from mlflow_migration.common.version_utils import has_skill_support
from tests.utils_test import create_output_dir
from tests.open_source.init_tests import mlflow_context

pytestmark = pytest.mark.skipif(
    not has_skill_support(),
    reason="Skill registry not supported in this MLflow version",
)

_GIT_URL = "https://github.com/acme/skills.git"
_GIT_DIGEST = "a" * 64


def _write_skill_dir(tmp_path, name: str, body: str = "Do the task.") -> str:
    """Create a local skill directory with a SKILL.md manifest and a supporting file."""
    skill_dir = tmp_path / f"{name}-{len(os.listdir(tmp_path))}"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Test skill {name}.\n---\n\n# {name}\n\n{body}\n"
    )
    (skill_dir / "scripts" / "run.py").write_text(f"print('{body}')\n")
    return str(skill_dir)


def _register_local_skill(
    client, tmp_path, name: str, body: str = "Do the task.", fresh: bool = True
):
    """
    Register a skill version with MLflow-hosted content. Skips if the server cannot host it.
    If fresh, an existing skill of that name (from a previous test run) is deleted first.
    """
    mlflow.set_tracking_uri(client.tracking_uri)
    if fresh:
        delete_skill(client, name)
    try:
        return mlflow.genai.register_skill(
            source=_write_skill_dir(tmp_path, name, body), name=name
        )
    except Exception as e:
        # Only a server that cannot store artifacts is skipped; anything else is a failure
        if "artifact" not in str(e).lower():
            raise
        pytest.skip(f"Tracking server cannot host skill content: {e}")


def _read_content(root: str) -> dict[str, str]:
    content = {}
    for dir_path, _, files in os.walk(root):
        for file in files:
            path = os.path.join(dir_path, file)
            with open(path, "r", encoding="utf-8") as f:
                content[os.path.relpath(path, root)] = f.read()
    return content


def test_parse_skill_identity():
    assert parse_skill_identity("code-review") == ("", "code-review")
    assert parse_skill_identity("@acme/code-review") == ("acme", "code-review")
    assert skill_dir_name("code-review") == "code-review"
    assert skill_dir_name("code-review", "acme") == "acme__code-review"
    with pytest.raises(ValueError):
        parse_skill_identity("@acme")


def test_export_import_skill(mlflow_context, tmp_path):
    """
    Export a skill with MLflow-hosted and Git-sourced versions, tags, an alias and a
    deprecated version, import it under a new name and compare source and destination.
    """
    src, dst = mlflow_context.client_src, mlflow_context.client_dst
    name = "test-skill-single"
    imported_name = f"{name}-imported"

    v1 = _register_local_skill(src, tmp_path, name)
    v2 = _register_local_skill(
        src, tmp_path, name, body="Do the task better.", fresh=False
    )
    v3 = src.create_skill_version(
        name=name,
        source=mlflow.genai.GitSource(_GIT_URL, ref="v1", subpath="skills/single"),
        digest=_GIT_DIGEST,
        status="draft",
    )
    src.update_skill(name=name, description="A test skill")
    src.set_skill_tag(name=name, key="team", value="ml")
    src.set_skill_version_tag(name=name, version=v2.version, key="reviewed", value="y")
    src.set_skill_alias(name=name, alias="production", version=v2.version)
    src.update_skill_version(name=name, version=v1.version, status="deprecated")

    output_dir = f"{mlflow_context.output_dir}/skill_single"
    create_output_dir(output_dir)

    exported = export_skill(skill_name=name, output_dir=output_dir, mlflow_client=src)
    assert exported is not None
    assert exported.name == name

    skill_info = read_file_mlflow(os.path.join(output_dir, "skill.json"))["skill"]
    assert [v["version"] for v in skill_info["versions"]] == [1, 2, 3]
    assert skill_info["versions"][0]["content_path"] == "versions/1/content"
    assert skill_info["versions"][2]["content_path"] is None
    assert os.path.exists(os.path.join(output_dir, "versions/2/content/SKILL.md"))

    delete_skill(dst, imported_name)
    result = import_skill(
        input_dir=output_dir, skill_name=imported_name, mlflow_client=dst
    )
    assert result == (imported_name, [1, 2, 3])

    skill = dst.get_skill(name=imported_name)
    assert skill.description == "A test skill"
    assert skill.tags == {"team": "ml"}
    assert skill.aliases == {"production": v2.version}

    src_versions = search_all_skill_versions(src, name)
    dst_versions = search_all_skill_versions(dst, imported_name)
    assert len(dst_versions) == 3
    for src_version, dst_version in zip(src_versions, dst_versions):
        assert dst_version.version == src_version.version
        assert dst_version.status == src_version.status
        assert dst_version.digest == src_version.digest
        assert dst_version.source_type == src_version.source_type
        assert dst_version.tags == src_version.tags
    assert str(dst_versions[0].status) == "deprecated"
    assert dst_versions[2].source == v3.source

    # Content of the imported MLflow-hosted version is the same as the exported content
    mlflow.set_tracking_uri(dst.tracking_uri)
    pulled = mlflow.genai.skills.pull(
        f"skills:/{imported_name}/2", destination=str(tmp_path / "pulled")
    )
    assert _read_content(pulled) == _read_content(
        os.path.join(output_dir, "versions/2/content")
    )
    assert "Do the task better." in _read_content(pulled)["SKILL.md"]


def test_import_skill_delete_existing(mlflow_context, tmp_path):
    """Importing twice reuses the existing version. Deleting first recreates the skill."""
    src, dst = mlflow_context.client_src, mlflow_context.client_dst
    name = "test-skill-delete"
    _register_local_skill(src, tmp_path, name)

    output_dir = f"{mlflow_context.output_dir}/skill_delete"
    create_output_dir(output_dir)
    assert export_skill(skill_name=name, output_dir=output_dir, mlflow_client=src)

    delete_skill(dst, name)
    assert import_skill(input_dir=output_dir, mlflow_client=dst) == (name, [1])
    assert import_skill(input_dir=output_dir, mlflow_client=dst) == (name, [1])
    assert import_skill(input_dir=output_dir, delete_skill=True, mlflow_client=dst) == (
        name,
        [1],
    )
    assert len(search_all_skill_versions(dst, name)) == 1


def test_promote_champion(mlflow_context, tmp_path):
    """
    Promotion workflow: the version marked 'champion' is exported and imported into
    another environment where it becomes the 'champion'. Then a newer version is promoted.
    """
    src, dst = mlflow_context.client_src, mlflow_context.client_dst
    name = "test-skill-champion"
    output_dir = f"{mlflow_context.output_dir}/skill_champion"
    delete_skill(dst, name)

    _register_local_skill(src, tmp_path, name, body="First.")
    v2 = _register_local_skill(src, tmp_path, name, body="Second.", fresh=False)
    v3 = _register_local_skill(src, tmp_path, name, body="Third.", fresh=False)
    src.set_skill_alias(name=name, alias="champion", version=v2.version)
    src.set_skill_alias(name=name, alias="challenger", version=v3.version)

    # Without the alias nothing is exported
    create_output_dir(output_dir)
    assert (
        export_skill(
            skill_name=name, output_dir=output_dir, alias="nope", mlflow_client=src
        )
        is None
    )

    # Promote version 2
    create_output_dir(output_dir)
    assert export_skill(
        skill_name=name, output_dir=output_dir, alias="champion", mlflow_client=src
    )
    skill_info = read_file_mlflow(os.path.join(output_dir, "skill.json"))["skill"]
    assert [v["version"] for v in skill_info["versions"]] == [2]
    assert skill_info["aliases"] == {"champion": 2}
    assert os.listdir(os.path.join(output_dir, "versions")) == ["2"]

    assert import_skill(input_dir=output_dir, mlflow_client=dst) == (name, [1])
    champion = dst.get_skill_version_by_alias(name=name, alias="champion")
    assert champion.version == 1
    assert champion.digest == v2.digest

    # Importing the same champion again does not create a new version
    assert import_skill(input_dir=output_dir, mlflow_client=dst) == (name, [1])
    assert len(search_all_skill_versions(dst, name)) == 1

    # Promote version 3: the destination gets a new version and the alias moves to it
    src.set_skill_alias(name=name, alias="champion", version=v3.version)
    create_output_dir(output_dir)
    assert export_skill(
        skill_name=name, output_dir=output_dir, alias="champion", mlflow_client=src
    )
    assert import_skill(input_dir=output_dir, mlflow_client=dst) == (name, [2])
    champion = dst.get_skill_version_by_alias(name=name, alias="champion")
    assert champion.version == 2
    assert champion.digest == v3.digest
    assert dst.get_skill(name=name).aliases == {"champion": 2, "challenger": 2}

    # Roll back to version 2: the already imported version is reused
    src.set_skill_alias(name=name, alias="champion", version=v2.version)
    create_output_dir(output_dir)
    assert export_skill(
        skill_name=name, output_dir=output_dir, alias="champion", mlflow_client=src
    )
    assert import_skill(input_dir=output_dir, mlflow_client=dst) == (name, [1])
    assert dst.get_skill_version_by_alias(name=name, alias="champion").version == 1
    assert len(search_all_skill_versions(dst, name)) == 2


def test_bulk_export_champions(mlflow_context, tmp_path):
    """Bulk export with an alias exports only skills having the alias."""
    src, dst = mlflow_context.client_src, mlflow_context.client_dst
    with_alias, without_alias = "test-skill-champ-yes", "test-skill-champ-no"
    _register_local_skill(src, tmp_path, with_alias)
    v2 = _register_local_skill(src, tmp_path, with_alias, body="Two.", fresh=False)
    _register_local_skill(src, tmp_path, without_alias)
    src.set_skill_alias(name=with_alias, alias="champion", version=v2.version)

    output_dir = f"{mlflow_context.output_dir}/skills_champions"
    create_output_dir(output_dir)
    export_result = export_skills(
        output_dir=output_dir,
        skill_names=[with_alias, without_alias],
        alias="champion",
        mlflow_client=src,
    )
    assert export_result["successful_exports"] == 1
    assert export_result["failed_exports"] == 0
    assert export_result["skipped_skills"] == [without_alias]
    assert not os.path.exists(os.path.join(output_dir, without_alias))

    delete_skill(dst, with_alias)
    import_result = import_skills(input_dir=output_dir, mlflow_client=dst)
    assert import_result["successful_imports"] == 1
    champion = dst.get_skill_version_by_alias(name=with_alias, alias="champion")
    assert champion.digest == v2.digest


def test_export_skill_not_found(mlflow_context):
    output_dir = f"{mlflow_context.output_dir}/skill_not_found"
    create_output_dir(output_dir)
    exported = export_skill(
        skill_name="test-skill-does-not-exist",
        output_dir=output_dir,
        mlflow_client=mlflow_context.client_src,
    )
    assert exported is None


def test_bulk_export_import_skills(mlflow_context, tmp_path):
    """Export all skills, including one scoped to an organization, and import them."""
    src, dst = mlflow_context.client_src, mlflow_context.client_dst
    names = ["test-skill-bulk-1", "test-skill-bulk-2"]
    for name in names:
        _register_local_skill(src, tmp_path, name)

    organization = "test-org"
    org_name = "test-skill-bulk-org"
    delete_skill(src, org_name, organization)
    src.create_skill_version(
        name=org_name,
        organization=organization,
        source=mlflow.genai.GitSource(_GIT_URL, ref="main"),
        digest=_GIT_DIGEST,
    )

    output_dir = f"{mlflow_context.output_dir}/skills_bulk"
    create_output_dir(output_dir)

    export_result = export_skills(
        output_dir=output_dir, skill_names=None, use_threads=False, mlflow_client=src
    )
    assert export_result["successful_exports"] >= len(names) + 1
    assert export_result["failed_exports"] == 0
    assert os.path.exists(os.path.join(output_dir, "test-org__test-skill-bulk-org"))

    import_result = import_skills(
        input_dir=output_dir, delete_skill=True, use_threads=False, mlflow_client=dst
    )
    assert import_result["successful_imports"] == export_result["successful_exports"]
    assert import_result["failed_imports"] == 0

    for name in names:
        assert len(search_all_skill_versions(dst, name)) == 1
    org_versions = search_all_skill_versions(dst, org_name, organization)
    assert len(org_versions) == 1
    assert org_versions[0].organization == organization


def test_export_specific_skills(mlflow_context, tmp_path):
    """Only the specified skills are exported."""
    src = mlflow_context.client_src
    for name in ["test-skill-a", "test-skill-b", "test-skill-c"]:
        _register_local_skill(src, tmp_path, name)

    output_dir = f"{mlflow_context.output_dir}/skills_specific"
    create_output_dir(output_dir)

    export_result = export_skills(
        output_dir=output_dir,
        skill_names=["test-skill-a", "test-skill-c"],
        use_threads=True,
        mlflow_client=src,
    )
    assert export_result["successful_exports"] == 2
    assert export_result["failed_exports"] == 0
    assert sorted(d for d in os.listdir(output_dir) if not d.endswith(".json")) == [
        "test-skill-a",
        "test-skill-c",
    ]


# ----------------------------------------------------------------------------------------
# Failure handling, without a tracking server: the client is a mock.
# ----------------------------------------------------------------------------------------

from types import SimpleNamespace
from unittest import mock

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED, RESOURCE_DOES_NOT_EXIST
from mlflow_migration.common.skill_utils import skill_exists
from mlflow_migration.skill import export_skill as export_skill_module
from mlflow_migration.skill.import_skill import _import_version
import mlflow_migration.bulk.export_skills as export_skills_module


def _mock_version(version, source, source_type="mlflow", digest="d" * 64, tags=None):
    return SimpleNamespace(
        name="s",
        organization="",
        version=version,
        source=source,
        source_type=source_type,
        digest=digest,
        status="active",
        tags=tags or {},
        aliases=[],
        created_by=None,
        last_updated_by=None,
        creation_timestamp=0,
        last_updated_timestamp=0,
    )


def test_skill_exists_only_absent_on_not_found():
    client = mock.Mock()
    client.get_skill.side_effect = MlflowException(
        "missing", error_code=RESOURCE_DOES_NOT_EXIST
    )
    assert skill_exists(client, "s") is False
    client.get_skill.side_effect = MlflowException(
        "denied", error_code=PERMISSION_DENIED
    )
    with pytest.raises(MlflowException):
        skill_exists(client, "s")


def test_delete_skill_failure_is_raised():
    client = mock.Mock()
    client.delete_skill.side_effect = MlflowException("denied")
    with pytest.raises(Exception, match="Failed to delete skill"):
        delete_skill(client, "s")


@pytest.mark.parametrize(
    "artifact_path,subpath",
    [
        ("/etc", None),
        ("~/.ssh", None),
        ("file:///etc", None),
        ("mlflow-artifacts:/skills/1/abc", "../.."),
        ("mlflow-artifacts:/skills/../../x", None),
        ("mlflow-artifacts:/skills/%2e%2e/x", None),
    ],
)
def test_export_refuses_content_outside_mlflow_artifacts(
    tmp_path, artifact_path, subpath
):
    from mlflow.entities.skill_source import MlflowSource

    source = MlflowSource.__new__(MlflowSource)
    object.__setattr__(source, "artifact_path", artifact_path)
    object.__setattr__(source, "subpath", subpath)
    client = mock.Mock(tracking_uri="http://localhost:1")
    with mock.patch(
        "mlflow.genai.skill_content.fetchers.artifacts.download_artifacts"
    ) as download:
        with pytest.raises(Exception):
            export_skill_module._download_content(
                client, _mock_version(1, source), str(tmp_path / "content")
            )
        download.assert_not_called()


def test_export_fails_when_version_content_fails(tmp_path):
    from mlflow.entities.skill_source import MlflowSource

    client = mock.Mock()
    client.get_skill.return_value = SimpleNamespace(
        name="s",
        organization="",
        aliases={},
        description=None,
        icons=None,
        workspace=None,
        status="active",
        tags={},
        latest_version=1,
        source_type="mlflow",
        created_by=None,
        last_updated_by=None,
        creation_timestamp=0,
        last_updated_timestamp=0,
    )
    version = _mock_version(1, MlflowSource(artifact_path="mlflow-artifacts:/x"))
    with (
        mock.patch.object(export_skill_module, "has_skill_support", return_value=True),
        mock.patch.object(
            export_skill_module, "search_all_skill_versions", return_value=[version]
        ),
        mock.patch.object(
            export_skill_module,
            "_download_content",
            side_effect=Exception("not served"),
        ),
    ):
        assert export_skill("s", str(tmp_path), mlflow_client=client) is None
    assert not os.path.exists(tmp_path / "skill.json")


def test_reused_version_is_claimed_once_and_keeps_its_tags(tmp_path):
    from mlflow.entities.skill_source import GitSource

    source = GitSource(url=_GIT_URL, ref="main")
    existing = _mock_version(
        7, source, source_type="git", digest=_GIT_DIGEST, tags={"owner": "dst"}
    )
    created = _mock_version(8, source, source_type="git", digest=_GIT_DIGEST)
    client = mock.Mock()
    client.create_skill_version.return_value = created
    info = {
        "source_type": "git",
        "source": source.to_dict(),
        "digest": _GIT_DIGEST,
        "status": "active",
        "tags": {"owner": "src", "team": "ml"},
    }
    dst_versions, claimed, problems = [existing], set(), []
    first = _import_version(
        client,
        "s",
        "",
        {**info, "version": 1},
        str(tmp_path),
        dst_versions,
        claimed,
        problems,
    )
    second = _import_version(
        client,
        "s",
        "",
        {**info, "version": 2},
        str(tmp_path),
        dst_versions,
        claimed,
        problems,
    )
    assert (first, second) == (7, 8)
    assert problems == []
    # The export is the source of truth: the reused version gets the exported tags
    reused_tags = {
        c.kwargs["key"]: c.kwargs["value"]
        for c in client.set_skill_version_tag.call_args_list
        if c.kwargs["version"] == 7
    }
    assert reused_tags == {"owner": "src", "team": "ml"}


def test_import_with_a_failed_alias_fails(tmp_path):
    from mlflow.entities.skill_source import GitSource
    from mlflow_migration.common.io_utils import write_export_file
    import mlflow_migration.skill.import_skill as import_skill_module

    source = GitSource(url=_GIT_URL, ref="main")
    write_export_file(
        str(tmp_path),
        "skill.json",
        __file__,
        {
            "skill": {
                "name": "s",
                "organization": "",
                "aliases": {"champion": 1},
                "versions": [
                    {
                        "version": 1,
                        "source_type": "git",
                        "source": source.to_dict(),
                        "digest": _GIT_DIGEST,
                        "status": "active",
                        "tags": {},
                    }
                ],
            }
        },
    )
    client = mock.Mock()
    client.get_skill.return_value = SimpleNamespace()
    client.create_skill_version.return_value = _mock_version(
        1, source, source_type="git", digest=_GIT_DIGEST
    )
    client.set_skill_alias.side_effect = MlflowException("denied")
    with (
        mock.patch.object(import_skill_module, "has_skill_support", return_value=True),
        mock.patch.object(
            import_skill_module, "search_all_skill_versions", return_value=[]
        ),
    ):
        assert import_skill(str(tmp_path), mlflow_client=client) is None


def test_export_skills_deduplicates_names(tmp_path):
    with (
        mock.patch.object(export_skills_module, "has_skill_support", return_value=True),
        mock.patch.object(
            export_skills_module, "export_skill", return_value=object()
        ) as single,
    ):
        summary = export_skills(
            str(tmp_path),
            skill_names=["code-review", "code-review", "@acme/x", "@acme/x"],
            mlflow_client=mock.Mock(),
        )
    assert single.call_count == 2
    assert summary["total_skills"] == 2


def test_reused_deprecated_version_gets_the_exported_status(tmp_path):
    from mlflow.entities.skill_source import GitSource

    source = GitSource(url=_GIT_URL, ref="main")
    existing = _mock_version(3, source, source_type="git", digest=_GIT_DIGEST)
    existing.status = "deprecated"
    client = mock.Mock()
    info = {
        "version": 1,
        "source_type": "git",
        "source": source.to_dict(),
        "digest": _GIT_DIGEST,
        "status": "active",
        "tags": {},
    }
    problems = []
    assert (
        _import_version(
            client, "s", "", info, str(tmp_path), [existing], set(), problems
        )
        == 3
    )
    client.update_skill_version.assert_called_once_with(
        name="s", version=3, organization="", status="active"
    )
    assert problems == []


def _write_export(tmp_path, versions, aliases=None):
    from mlflow_migration.common.io_utils import write_export_file

    write_export_file(
        str(tmp_path),
        "skill.json",
        __file__,
        {
            "skill": {
                "name": "s",
                "organization": "",
                "aliases": aliases or {},
                "versions": versions,
            }
        },
    )


@pytest.mark.parametrize(
    "content_path", ["../outside", "/etc", "versions/../../outside", "C:/x", "."]
)
def test_import_refuses_content_outside_the_export(tmp_path, content_path):
    import mlflow_migration.skill.import_skill as import_skill_module

    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (tmp_path / "outside").mkdir()
    _write_export(
        export_dir,
        [{"version": 1, "source_type": "mlflow", "content_path": content_path}],
    )
    client = mock.Mock()
    with mock.patch.object(import_skill_module, "has_skill_support", return_value=True):
        assert (
            import_skill(str(export_dir), delete_skill=True, mlflow_client=client)
            is None
        )
    # Nothing in the destination was touched, the existing skill was not deleted
    client.delete_skill.assert_not_called()
    client.create_skill_version.assert_not_called()


def test_invalid_export_never_deletes_the_destination_skill(tmp_path):
    import mlflow_migration.skill.import_skill as import_skill_module

    _write_export(
        tmp_path,
        [{"version": 1, "source_type": "mlflow", "content_path": "versions/1/content"}],
    )
    client = mock.Mock()
    with mock.patch.object(import_skill_module, "has_skill_support", return_value=True):
        assert (
            import_skill(str(tmp_path), delete_skill=True, mlflow_client=client) is None
        )
    client.delete_skill.assert_not_called()


def test_reexport_clears_an_earlier_export(tmp_path):
    (tmp_path / "versions" / "9" / "content").mkdir(parents=True)
    (tmp_path / "skill.json").write_text("{}")
    client = mock.Mock()
    client.get_skill.side_effect = MlflowException("boom")
    with mock.patch.object(export_skill_module, "has_skill_support", return_value=True):
        assert export_skill("s", str(tmp_path), mlflow_client=client) is None
    # The failed export ran before the cleanup, so the old export is untouched...
    assert (tmp_path / "skill.json").exists()
    client.get_skill.side_effect = None
    client.get_skill.return_value = SimpleNamespace(
        name="s",
        organization="",
        aliases={},
        description=None,
        icons=None,
        workspace=None,
        status="active",
        tags={},
        latest_version=None,
        source_type=None,
        created_by=None,
        last_updated_by=None,
        creation_timestamp=0,
        last_updated_timestamp=0,
    )
    with (
        mock.patch.object(export_skill_module, "has_skill_support", return_value=True),
        mock.patch.object(
            export_skill_module, "search_all_skill_versions", return_value=[]
        ),
    ):
        assert export_skill("s", str(tmp_path), mlflow_client=client) is not None
    # ...and a successful one leaves only its own content
    assert not (tmp_path / "versions").exists()


def test_export_all_marks_failed_skills_incomplete():
    from mlflow_migration.bulk.export_all import _skills_complete

    assert _skills_complete({"total_skills": 2, "failed_exports": 0})
    assert _skills_complete({"unsupported": True})
    assert not _skills_complete({"failed_exports": 1})
    assert not _skills_complete({"error": "boom"})


def test_export_skills_on_a_server_without_a_skill_registry(tmp_path):
    from mlflow.protos.databricks_pb2 import ENDPOINT_NOT_FOUND
    from mlflow_migration.bulk.export_all import _skills_complete

    client = mock.Mock()
    client.search_skills.side_effect = MlflowException(
        "404", error_code=ENDPOINT_NOT_FOUND
    )
    with mock.patch.object(
        export_skills_module, "has_skill_support", return_value=True
    ):
        result = export_skills(str(tmp_path), mlflow_client=client)
    assert result == {"unsupported": True, "server": True}
    # export-all does not fail for a server that has no skills to export
    assert _skills_complete(result)


def test_export_skills_empty_list_exports_nothing(tmp_path):
    client = mock.Mock()
    with (
        mock.patch.object(export_skills_module, "has_skill_support", return_value=True),
        mock.patch.object(export_skills_module, "search_all_skills") as search,
        mock.patch.object(export_skills_module, "export_skill") as single,
    ):
        summary = export_skills(str(tmp_path), skill_names=[], mlflow_client=client)
    search.assert_not_called()
    single.assert_not_called()
    assert summary["total_skills"] == 0


def test_export_skills_cli_refuses_an_empty_skill_file(tmp_path):
    from click.testing import CliRunner

    names = tmp_path / "skills.txt"
    names.write_text("\n  \n")
    with mock.patch.object(export_skills_module, "export_skills") as bulk:
        result = CliRunner().invoke(
            export_skills_module.main,
            ["--output-dir", str(tmp_path / "out"), "--skills", str(names)],
        )
    assert result.exit_code != 0
    bulk.assert_not_called()


def test_import_skills_ignores_directories_of_an_earlier_export(tmp_path):
    from mlflow_migration.common.io_utils import write_export_file
    from mlflow_migration.bulk.import_skills import _find_skill_directories

    for name in ("current", "stale"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "skill.json").write_text("{}")
    write_export_file(
        str(tmp_path), "skills_summary.json", __file__, {"skill_dirs": ["current"]}
    )
    assert [d["name"] for d in _find_skill_directories(str(tmp_path))] == ["current"]


def test_export_leaves_a_directory_without_an_earlier_export_alone(tmp_path):
    (tmp_path / "versions" / "keep").mkdir(parents=True)
    client = mock.Mock()
    client.get_skill.return_value = SimpleNamespace(
        name="s",
        organization="",
        aliases={},
        description=None,
        icons=None,
        workspace=None,
        status="active",
        tags={},
        latest_version=None,
        source_type=None,
        created_by=None,
        last_updated_by=None,
        creation_timestamp=0,
        last_updated_timestamp=0,
    )
    with (
        mock.patch.object(export_skill_module, "has_skill_support", return_value=True),
        mock.patch.object(
            export_skill_module, "search_all_skill_versions", return_value=[]
        ),
    ):
        # Refused: the directory is not an earlier skill export, and nothing is touched
        assert export_skill("s", str(tmp_path), mlflow_client=client) is None
    assert (tmp_path / "versions" / "keep").is_dir()


def test_reused_draft_version_reaches_deprecated_through_active(tmp_path):
    from mlflow.entities.skill_source import GitSource

    source = GitSource(url=_GIT_URL, ref="main")
    existing = _mock_version(4, source, source_type="git", digest=_GIT_DIGEST)
    existing.status = "draft"
    client = mock.Mock()
    info = {
        "version": 1,
        "source_type": "git",
        "source": source.to_dict(),
        "digest": _GIT_DIGEST,
        "status": "deprecated",
        "tags": {},
    }
    problems = []
    _import_version(client, "s", "", info, str(tmp_path), [existing], set(), problems)
    assert [c.kwargs["status"] for c in client.update_skill_version.call_args_list] == [
        "active",
        "deprecated",
    ]
    assert problems == []


def test_import_refuses_content_changed_since_the_export(tmp_path):
    import mlflow_migration.skill.import_skill as import_skill_module

    content = tmp_path / "versions" / "1" / "content"
    content.mkdir(parents=True)
    (content / "SKILL.md").write_text("changed after the export")
    _write_export(
        tmp_path,
        [
            {
                "version": 1,
                "source_type": "mlflow",
                "content_path": "versions/1/content",
                "digest": "0" * 64,
            }
        ],
    )
    client = mock.Mock()
    with mock.patch.object(import_skill_module, "has_skill_support", return_value=True):
        assert (
            import_skill(str(tmp_path), delete_skill=True, mlflow_client=client) is None
        )
    client.delete_skill.assert_not_called()
    client.create_skill_version.assert_not_called()


def test_failed_reexport_keeps_the_earlier_export(tmp_path):
    from mlflow.entities.skill_source import MlflowSource

    (tmp_path / "versions" / "1" / "content").mkdir(parents=True)
    (tmp_path / "versions" / "1" / "content" / "SKILL.md").write_text("earlier")
    (tmp_path / "skill.json").write_text('{"earlier": true}')
    client = mock.Mock()
    client.get_skill.return_value = SimpleNamespace(
        name="s",
        organization="",
        aliases={},
        description=None,
        icons=None,
        workspace=None,
        status="active",
        tags={},
        latest_version=1,
        source_type="mlflow",
        created_by=None,
        last_updated_by=None,
        creation_timestamp=0,
        last_updated_timestamp=0,
    )
    version = _mock_version(1, MlflowSource(artifact_path="mlflow-artifacts:/x"))
    with (
        mock.patch.object(export_skill_module, "has_skill_support", return_value=True),
        mock.patch.object(
            export_skill_module, "search_all_skill_versions", return_value=[version]
        ),
        mock.patch.object(
            export_skill_module, "_download_content", side_effect=Exception("timeout")
        ),
    ):
        assert export_skill("s", str(tmp_path), mlflow_client=client) is None
    assert (tmp_path / "skill.json").read_text() == '{"earlier": true}'
    assert (
        tmp_path / "versions" / "1" / "content" / "SKILL.md"
    ).read_text() == "earlier"
    # No staging directory is left behind
    assert sorted(os.listdir(tmp_path)) == ["skill.json", "versions"]


def test_skill_cli_accepts_an_organization_identity():
    from mlflow_migration.common.skill_utils import split_skill_identity

    assert split_skill_identity("@acme/review", None) == ("review", "acme")
    assert split_skill_identity("@acme/review", "acme") == ("review", "acme")
    assert split_skill_identity("review", "acme") == ("review", "acme")
    # No organization given: None, so an import rename keeps the exported organization
    assert split_skill_identity("review", None) == ("review", None)
    with pytest.raises(ValueError):
        split_skill_identity("@acme/review", "other")


def test_import_rename_keeps_the_exported_organization(tmp_path):
    from click.testing import CliRunner
    import mlflow_migration.skill.import_skill as import_skill_module

    with mock.patch.object(
        import_skill_module, "import_skill", return_value=("x", [])
    ) as imp:
        CliRunner().invoke(
            import_skill_module.main,
            ["--input-dir", str(tmp_path), "--skill-name", "review-v2"],
        )
    assert imp.call_args.kwargs["organization"] is None
    assert imp.call_args.kwargs["skill_name"] == "review-v2"


def test_replace_export_restores_the_earlier_export_when_a_move_fails(tmp_path):
    out, staging = tmp_path / "out", tmp_path / "out" / ".staging"
    (out / "versions" / "1").mkdir(parents=True)
    (out / "skill.json").write_text("earlier")
    (staging / "versions" / "2").mkdir(parents=True)
    (staging / "skill.json").write_text("new")
    real_replace = os.replace

    def failing_replace(src, dst):
        if str(src).endswith(os.path.join(".staging", "skill.json")):
            raise OSError("locked")
        return real_replace(src, dst)

    with mock.patch.object(
        export_skill_module.os, "replace", side_effect=failing_replace
    ):
        with pytest.raises(OSError):
            export_skill_module._replace_export(str(staging), str(out), True)
    assert (out / "skill.json").read_text() == "earlier"
    assert (out / "versions" / "1").is_dir()
    assert not (out / "versions" / "2").exists()


@pytest.mark.parametrize(
    "status,exit_code",
    [
        ({"skills_complete": True, "failed_skills": []}, 0),
        # A server without a skill registry is only a warning
        ({"skills_complete": True, "failed_skills": [], "skills_error": None}, 0),
        # Reading the registry failed: the export is incomplete
        ({"skills_complete": False, "failed_skills": [], "skills_error": "500"}, 1),
        ({"skills_complete": False, "failed_skills": ["a"]}, 1),
    ],
)
def test_export_all_exit_code(tmp_path, status, exit_code):
    from click.testing import CliRunner
    import mlflow_migration.bulk.export_all as export_all_module

    with mock.patch.object(export_all_module, "export_all", return_value=status):
        result = CliRunner().invoke(
            export_all_module.main, ["--output-dir", str(tmp_path)]
        )
    assert result.exit_code == exit_code


def test_file_store_has_no_skill_registry():
    client = mock.Mock()
    client.search_skills.side_effect = NotImplementedError("FileStore")
    from mlflow_migration.common.skill_utils import server_has_skill_registry

    assert server_has_skill_registry(client) is False


@pytest.mark.parametrize("env_uri", [None, "http://from-env:5000"])
def test_content_pull_restores_the_tracking_uri(tmp_path, monkeypatch, env_uri):
    import mlflow.tracking._tracking_service.utils as tracking_utils
    from mlflow.entities.skill_source import MlflowSource

    if env_uri:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", env_uri)
    else:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(tracking_utils, "_tracking_uri", None)
    seen = []

    def fake_pull(version, destination):
        seen.append(mlflow.get_tracking_uri())

    client = mock.Mock(tracking_uri="http://source:5000")
    version = _mock_version(1, MlflowSource(artifact_path="mlflow-artifacts:/x"))
    with mock.patch("mlflow.genai.skill_content.pull.pull_skill_version", fake_pull):
        export_skill_module._download_content(client, version, str(tmp_path / "c"))
    assert seen == ["http://source:5000"]
    assert tracking_utils._tracking_uri is None
    assert os.environ.get("MLFLOW_TRACKING_URI") == env_uri


def test_import_refuses_a_string_external_source(tmp_path):
    from mlflow_migration.skill.import_skill import _validate_version

    with pytest.raises(Exception, match="exported reference"):
        _validate_version(
            {"version": 1, "source_type": "git", "source": "/home/u/x.tar.gz"},
            str(tmp_path),
        )


def test_failed_restore_keeps_the_earlier_export(tmp_path):
    out, staging = tmp_path / "out", tmp_path / "out" / ".staging"
    (out / "versions" / "1").mkdir(parents=True)
    (out / "skill.json").write_text("earlier")
    (staging / "versions" / "2").mkdir(parents=True)
    (staging / "skill.json").write_text("new")
    real_replace = os.replace

    def failing_replace(src, dst):
        # Moving the new skill.json in fails, and so does putting the earlier one back
        if str(src).endswith(os.path.join(".staging", "skill.json")) or str(
            src
        ).endswith(os.path.join(".earlier", "skill.json")):
            raise OSError("locked")
        return real_replace(src, dst)

    with mock.patch.object(
        export_skill_module.os, "replace", side_effect=failing_replace
    ):
        with pytest.raises(export_skill_module._EarlierExportNotRestored):
            export_skill_module._replace_export(str(staging), str(out), True)
    assert (staging / ".earlier" / "skill.json").read_text() == "earlier"


def test_has_skill_support_counts_dev_builds():
    from packaging import version as pkg_version
    import mlflow_migration.common.version_utils as version_utils

    for v, expected in (("3.18.0.dev0", True), ("3.18.0rc1", True), ("3.17.2", False)):
        with mock.patch.object(
            version_utils, "get_mlflow_version", return_value=pkg_version.parse(v)
        ):
            assert version_utils.has_skill_support() is expected
