"""
Export the entire tracking server - all registerered models, experiments, runs and the Databricks notebook associated with the run.
"""

import os
import sys
import time
import click
import mlflow

from mlflow_migration.common.click_options import (
    opt_output_dir,
    opt_export_latest_versions,
    opt_stages,
    opt_export_permissions,
    opt_run_start_time,
    opt_export_deleted_runs,
    opt_export_version_model,
    opt_notebook_formats,
    opt_use_threads,
)
from mlflow_migration.common.iterators import SearchExperimentsIterator
from mlflow_migration.common import utils, io_utils
from mlflow_migration.client.client_utils import create_mlflow_client
from mlflow_migration.bulk.export_models import export_models
from mlflow_migration.bulk.export_experiments import export_experiments
from mlflow_migration.bulk.export_prompts import export_prompts
from mlflow_migration.bulk.export_skills import export_skills

ALL_STAGES = "Production,Staging,Archived,None"

_logger = utils.getLogger(__name__)


def export_all(
    output_dir,
    run_start_time=None,
    stages="",
    export_latest_versions=False,
    export_deleted_runs=False,
    export_version_model=False,
    export_permissions=False,
    notebook_formats=None,
    use_threads=False,
    mlflow_client=None,
):
    mlflow_client = mlflow_client or create_mlflow_client()
    start_time = time.time()
    res_models = export_models(
        mlflow_client=mlflow_client,
        model_names="all",
        output_dir=output_dir,
        stages=stages,
        export_latest_versions=export_latest_versions,
        export_all_runs=True,
        export_deleted_runs=export_deleted_runs,
        export_permissions=export_permissions,
        export_version_model=export_version_model,
        notebook_formats=notebook_formats,
        use_threads=use_threads,
    )

    # Only import those experiments not exported by above export_models()
    exported_exp_names = res_models["experiments"]["experiment_names"]
    all_exps = SearchExperimentsIterator(mlflow_client)
    all_exp_names = [exp.name for exp in all_exps]
    remaining_exp_names = list(set(all_exp_names) - set(exported_exp_names))

    res_exps = export_experiments(
        mlflow_client=mlflow_client,
        experiments=remaining_exp_names,
        output_dir=os.path.join(output_dir, "experiments"),
        export_permissions=export_permissions,
        run_start_time=run_start_time,
        export_deleted_runs=export_deleted_runs,
        notebook_formats=notebook_formats,
        use_threads=use_threads,
    )

    # Export prompts (returns dict with status)
    res_prompts = None
    try:
        _logger.info("Exporting prompts...")
        res_prompts = export_prompts(
            output_dir=os.path.join(output_dir, "prompts"),
            prompt_names=None,  # Export all prompts
            use_threads=use_threads,
            mlflow_client=mlflow_client,
        )
        # Log if unsupported but don't fail
        if res_prompts and "unsupported" in res_prompts:
            _logger.warning(
                f"Prompts not supported in MLflow {res_prompts.get('mlflow_version')}"
            )
        elif res_prompts and "error" in res_prompts:
            _logger.warning(f"Failed to export prompts: {res_prompts['error']}")
    except Exception as e:
        _logger.warning(f"Failed to export prompts: {e}")
        res_prompts = {"error": str(e)}

    # Export skills (returns dict with status)
    res_skills = None
    try:
        _logger.info("Exporting skills...")
        res_skills = export_skills(
            output_dir=os.path.join(output_dir, "skills"),
            skill_names=None,  # Export all skills
            use_threads=use_threads,
            mlflow_client=mlflow_client,
        )
        # Log if unsupported but don't fail
        if res_skills and "unsupported" in res_skills:
            if res_skills.get("server"):
                _logger.warning(
                    "Skills skipped: the tracking server has no skill registry (MLflow 3.18.0+)"
                )
            else:
                _logger.warning(
                    f"Skills not supported in MLflow {res_skills.get('mlflow_version')}"
                )
        elif res_skills and "error" in res_skills:
            _logger.warning(f"Failed to export skills: {res_skills['error']}")
        elif res_skills and res_skills.get("failed_exports"):
            _logger.warning(
                f"{res_skills['failed_exports']} skill(s) failed to export: {res_skills['failed_skills']}"
            )
    except Exception as e:
        _logger.warning(f"Failed to export skills: {e}")
        res_skills = {"error": str(e)}

    duration = round(time.time() - start_time, 1)
    info_attr = {
        "options": {
            "stages": ALL_STAGES,
            "export_latest_versions": export_latest_versions,
            "export_permissions": export_permissions,
            "notebook_formats": notebook_formats,
            "use_threads": use_threads,
            "output_dir": output_dir,
        },
        "status": {
            "duration": duration,
            "models": res_models,
            "experiments": res_exps,
            "prompts": res_prompts,
            "skills": res_skills,
            # False when skills could not be exported (not when the registry is unsupported)
            "skills_complete": _skills_complete(res_skills),
            "failed_skills": (res_skills or {}).get("failed_skills", []),
            "skills_error": (res_skills or {}).get("error"),
        },
    }
    io_utils.write_export_file(output_dir, "manifest.json", __file__, {}, info_attr)
    _logger.info(f"Duration for entire tracking server export: {duration} seconds")
    return info_attr["status"]


def _skills_complete(res_skills: dict | None) -> bool:
    if not res_skills or "unsupported" in res_skills:
        return True
    return "error" not in res_skills and not res_skills.get("failed_exports")


@click.command()
@opt_output_dir
@opt_export_latest_versions
@opt_stages
@opt_run_start_time
@opt_export_deleted_runs
@opt_export_version_model
@opt_export_permissions
@opt_notebook_formats
@opt_use_threads
def main(
    output_dir,
    stages,
    export_latest_versions,
    run_start_time,
    export_deleted_runs,
    export_version_model,
    export_permissions,
    notebook_formats,
    use_threads,
):
    _logger.info("Options:")
    for k, v in locals().items():
        _logger.info(f"  {k}: {v}")
    status = export_all(
        output_dir=output_dir,
        stages=stages,
        run_start_time=run_start_time,
        export_latest_versions=export_latest_versions,
        export_deleted_runs=export_deleted_runs,
        export_version_model=export_version_model,
        export_permissions=export_permissions,
        notebook_formats=notebook_formats,
        use_threads=use_threads,
    )
    # A server without a skill registry is only a warning; any other skill failure (a skill,
    # or reading the registry) fails the run so an incomplete export is never reported as done
    if status and status.get("skills_error"):
        _logger.error(
            f"Export incomplete: skills could not be exported: {status['skills_error']}"
        )
        sys.exit(1)
    if status and status.get("failed_skills"):
        _logger.error(
            f"Export incomplete: skills failed to export: {status['failed_skills']} (see manifest.json)"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
