"""
Exports an MLflow skill to a directory: either all its versions or only the version an
alias (e.g. 'champion') points to.

Skills live in the MLflow Skill Registry (MLflow 3.18.0+). The content of a skill version
is either hosted by MLflow itself (uploaded from a local directory) or lives in an external
source (Git, OCI or ZIP). MLflow-hosted content is downloaded into the export directory.
External sources are exported by reference since the registry only stores a pointer to them.
"""

import os
import sys
import posixpath
import shutil
import tempfile
import threading
from urllib.parse import unquote, urlsplit
import click
import mlflow
from mlflow.exceptions import RestException

from mlflow_migration.common import utils, io_utils
from mlflow_migration.common.click_options import opt_output_dir
from mlflow_migration.common.timestamp_utils import adjust_timestamps
from mlflow_migration.common.version_utils import has_skill_support, log_version_info
from mlflow_migration.common.skill_utils import (
    SKILL_FILE,
    format_skill_identity,
    search_all_skill_versions,
    split_skill_identity,
    skill_not_supported_message,
)
from mlflow_migration.client.client_utils import create_mlflow_client

_logger = utils.getLogger(__name__)

_TIMESTAMP_KEYS = ["creation_timestamp", "last_updated_timestamp"]


def export_skill(
    skill_name: str,
    output_dir: str,
    organization: str = "",
    alias: str | None = None,
    mlflow_client: mlflow.MlflowClient | None = None,
) -> object | None:
    """
    Export a skill to a directory.

    :param skill_name: Name of the skill to export.
    :param output_dir: Output directory.
    :param organization: Optional organization the skill is scoped to.
    :param alias: Export only the version this alias (e.g. 'champion') points to.
        If None, all versions are exported.
    :param mlflow_client: MLflow client.
    :return: Skill object or None if export failed.
    """

    if not has_skill_support():
        raise Exception(skill_not_supported_message())

    mlflow_client = mlflow_client or create_mlflow_client()
    log_version_info()

    organization = organization or ""
    identity = format_skill_identity(skill_name, organization)

    try:
        skill = mlflow_client.get_skill(name=skill_name, organization=organization)
        aliases = dict(skill.aliases) if skill.aliases else {}
        if alias:
            version = mlflow_client.get_skill_version_by_alias(
                name=skill_name, alias=alias, organization=organization
            )
            versions = [version]
            # Keep only the aliases of the exported version
            aliases = {
                k: v for k, v in aliases.items() if int(v) == int(version.version)
            }
            _logger.info(
                f"Exporting skill '{identity}' version {version.version} (alias '{alias}')"
            )
        else:
            versions = search_all_skill_versions(
                mlflow_client, skill_name, organization
            )
            _logger.info(
                f"Exporting skill '{identity}' with {len(versions)} version(s)"
            )

        os.makedirs(output_dir, exist_ok=True)
        earlier_export = os.path.isfile(os.path.join(output_dir, SKILL_FILE))
        if not earlier_export and os.path.exists(os.path.join(output_dir, "versions")):
            raise Exception(
                f"Output directory '{output_dir}' has a 'versions' directory that is not part "
                "of a skill export"
            )
        # The export is built in a staging directory beside the output and moved into place
        # only once complete, so a failed re-export leaves an earlier export as it was.
        staging = tempfile.mkdtemp(prefix=".skill-export-", dir=output_dir)
        keep_staging = False
        try:
            versions_info = [
                _export_version(mlflow_client, version, staging, identity)
                for version in versions
            ]

            skill_info = {
                "name": skill.name,
                "organization": skill.organization or "",
                "description": skill.description,
                "icons": skill.icons,
                "workspace": skill.workspace,
                "status": _to_str(skill.status),
                "tags": dict(skill.tags) if skill.tags else {},
                "aliases": aliases,
                "latest_version": skill.latest_version,
                "source_type": _to_str(skill.source_type),
                "created_by": skill.created_by,
                "last_updated_by": skill.last_updated_by,
                "creation_timestamp": skill.creation_timestamp,
                "last_updated_timestamp": skill.last_updated_timestamp,
                "versions": versions_info,
            }
            adjust_timestamps(skill_info, _TIMESTAMP_KEYS)

            io_utils.write_export_file(
                staging,
                SKILL_FILE,
                __file__,
                {"skill": skill_info},
                {"export_alias": alias} if alias else None,
            )
            _replace_export(staging, output_dir, earlier_export)
        except _EarlierExportNotRestored:
            keep_staging = True
            raise
        finally:
            if not keep_staging:
                shutil.rmtree(staging, ignore_errors=True)

        _logger.info(f"Successfully exported skill '{identity}'")
        return skill

    except RestException as e:
        _logger.error(
            f"Skill export failed: {{'skill': '{identity}', 'RestException': {e.json}}}"
        )
        return None
    except Exception as e:
        _logger.error(
            f"Skill export failed: {{'skill': '{identity}', 'Exception': {str(e)}}}"
        )
        return None


def _to_str(value) -> str | None:
    return None if value is None else str(value)


def _source_to_dict(source) -> dict | str | None:
    """Convert a typed skill source (GitSource, OCISource, ZipSource, MlflowSource) to a dict."""
    if source is None or isinstance(source, str):
        return source
    return source.to_dict()


def _export_version(
    mlflow_client: mlflow.MlflowClient, version, output_dir: str, identity: str
) -> dict:
    """Build the export data of a skill version and download its content if MLflow hosts it."""
    from mlflow.entities.skill_source import MlflowSource

    version_info = {
        "version": version.version,
        "source_type": _to_str(version.source_type),
        "source": _source_to_dict(version.source),
        "digest": version.digest,
        "status": _to_str(version.status),
        "tags": dict(version.tags) if version.tags else {},
        "aliases": list(version.aliases) if version.aliases else [],
        "content_path": None,
        "created_by": version.created_by,
        "last_updated_by": version.last_updated_by,
        "creation_timestamp": version.creation_timestamp,
        "last_updated_timestamp": version.last_updated_timestamp,
    }
    adjust_timestamps(version_info, _TIMESTAMP_KEYS)

    if isinstance(version.source, MlflowSource):
        # A POSIX path in skill.json, so an export made on one OS imports on another
        content_path = posixpath.join("versions", str(version.version), "content")
        try:
            _download_content(
                mlflow_client,
                version,
                os.path.join(output_dir, *content_path.split("/")),
            )
        except Exception as e:
            # Fails the whole skill export: an export without a version's content would be
            # reported as complete, and the content can be gone once the source is retired.
            raise Exception(
                f"Failed to download content of skill '{identity}' version {version.version}: {e}"
            ) from e
        version_info["content_path"] = content_path
    return version_info


# MLflow's skill fetchers download through the process-global tracking URI. Every pull holds
# this lock while the URI is set to its client's, so concurrent exports never read each
# other's URI. Downloads are serialized; the export of each skill's metadata is not.
_TRACKING_URI_LOCK = threading.Lock()


class _EarlierExportNotRestored(Exception):
    """A failed export swap could not put the earlier export back."""


def _replace_export(staging: str, output_dir: str, earlier_export: bool) -> None:
    """
    Move a complete export from staging into output_dir, replacing an earlier export.
    The earlier export is first moved aside into staging and put back if a move fails.
    """
    entries = ["versions", SKILL_FILE]
    old = os.path.join(staging, ".earlier")
    os.makedirs(old)
    moved_aside, moved_in = [], []
    try:
        if earlier_export:
            for entry in entries:
                if os.path.exists(os.path.join(output_dir, entry)):
                    os.replace(
                        os.path.join(output_dir, entry), os.path.join(old, entry)
                    )
                    moved_aside.append(entry)
        for entry in entries:
            if os.path.exists(os.path.join(staging, entry)):
                os.replace(
                    os.path.join(staging, entry), os.path.join(output_dir, entry)
                )
                moved_in.append(entry)
    except BaseException as e:
        try:
            for entry in moved_in:
                path = os.path.join(output_dir, entry)
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
            for entry in moved_aside:
                os.replace(os.path.join(old, entry), os.path.join(output_dir, entry))
        except Exception as restore_error:
            # Never delete the only copy: the caller keeps the staging directory
            raise _EarlierExportNotRestored(
                f"The earlier export could not be put back ({restore_error}); it is kept "
                f"in '{old}'"
            ) from e
        raise


def _download_content(
    mlflow_client: mlflow.MlflowClient, version, content_dir: str
) -> None:
    """
    Download the MLflow-hosted content of a skill version into content_dir with MLflow's own
    pull, which only fetches from a remote MLflow artifact location, keeps the subpath inside
    it, rejects links and special files, caps the size and verifies the recorded digest.
    """
    try:
        from mlflow.genai.skill_content.pull import pull_skill_version
        import mlflow.tracking._tracking_service.utils as tracking_utils
    except ImportError as e:
        raise Exception(
            f"MLflow {mlflow.__version__} does not provide the skill content API this tool "
            f"uses (tested with MLflow 3.18): {e}"
        ) from e

    # MLflow accepts '..' inside the location itself; refuse it here so no segment climbs out.
    location = version.source.artifact_path
    segments = unquote(urlsplit(location).path).replace("\\", "/").split("/")
    if ".." in segments:
        raise Exception(f"Skill content location '{location}' contains a '..' segment")

    if os.path.exists(content_dir):
        shutil.rmtree(content_dir)
    os.makedirs(os.path.dirname(content_dir), exist_ok=True)

    with _TRACKING_URI_LOCK:
        # set_tracking_uri changes both the global URI and the MLFLOW_TRACKING_URI variable;
        # both are put back exactly, so a URI that came from the environment stays in effect.
        saved_uri = tracking_utils._tracking_uri
        saved_env = os.environ.get("MLFLOW_TRACKING_URI")
        tracking_utils.set_tracking_uri(mlflow_client.tracking_uri)
        try:
            pull_skill_version(version, content_dir)
        finally:
            tracking_utils._tracking_uri = saved_uri
            if saved_env is None:
                os.environ.pop("MLFLOW_TRACKING_URI", None)
            else:
                os.environ["MLFLOW_TRACKING_URI"] = saved_env


@click.command()
@click.option(
    "--skill-name", help="Name of the skill to export.", type=str, required=True
)
@click.option(
    "--organization",
    help="Organization the skill is scoped to. Default is no organization.",
    type=str,
    default="",
    show_default=False,
)
@click.option(
    "--alias",
    help="Export only the version this alias points to (e.g. 'champion'). Default is to export all versions.",
    type=str,
    required=False,
)
@opt_output_dir
def main(skill_name, organization, alias, output_dir):
    _logger.info("Options:")
    for k, v in locals().items():
        _logger.info(f"  {k}: {v}")

    try:
        skill_name, organization = split_skill_identity(skill_name, organization)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--skill-name")
    result = export_skill(
        skill_name=skill_name,
        organization=organization,
        alias=alias,
        output_dir=output_dir,
    )
    if result is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
