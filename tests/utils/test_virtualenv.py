from pathlib import Path
from unittest import mock

from mlflow.utils.environment import _PythonEnv
from mlflow.utils.virtualenv import _create_virtualenv


def test_create_virtualenv_installs_pip_requirements_override_from_file(tmp_path):
    requirements = ["numpy<2", "mlflow[extras, genai]", 'six; sys_platform == "linux"']
    installed = []

    def record_requirements(cmd, **kwargs):
        match str(cmd[-1]).split(" --quiet -r "):
            case [_, req_file]:
                installed.extend(Path(req_file.strip("\"'")).read_text().splitlines())

    with mock.patch(
        "mlflow.utils.virtualenv._exec_cmd", side_effect=record_requirements
    ) as mock_exec:
        _create_virtualenv(
            local_model_path=tmp_path,
            python_env=_PythonEnv(python="3.11", build_dependencies=[], dependencies=[]),
            env_dir=tmp_path / "env",
            pip_requirements_override=requirements,
        )

    assert mock_exec.call_count == 2
    assert installed == requirements
