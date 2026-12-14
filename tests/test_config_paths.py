"""Tests for repo-root path resolution, overrides, weight/cache split, and hardware profiles."""

from __future__ import annotations

import os
import sys
import types
import warnings
from pathlib import Path

import pytest
import yaml

from cvwb.config import (
    ENV_VAR_PATH_KEYS,
    find_repo_root,
    list_profiles,
    load_config,
    load_profile,
)
from cvwb.env import (
    CACHE_SENSITIVE_MODULES,
    _BOOTSTRAPPED_ROOTS,
    bootstrap,
    is_bootstrapped,
    reset_bootstrap_state,
    resolve_device,
)


def _make_temp_repo(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'cvwb'\n", encoding="utf-8")
    profiles_dir = tmp_path / "configs" / "profiles"
    profiles_dir.mkdir(parents=True)

    paths_cfg = {
        "default_profile": "rtx3070_8gb",
        "paths": {
            "data_root": "./datasets",
            "model_root": "./model_zoo/weights",
            "runs_root": "./runs",
            "cache_root": "./runs/cache",
        },
        "data_subdirs": {
            "fiftyone_zoo_datasets": "fiftyone_zoo",
        },
        "model_subdirs": {
            "torch": "torch",
            "huggingface": "huggingface",
            "hf_hub": "huggingface/hub",
            "timm": "timm",
            "ultralytics": "ultralytics",
            "fiftyone_zoo_models": "fiftyone",
        },
        "cache_subdirs": {
            "ultralytics": "ultralytics",
            "fiftyone_db": "fiftyone/db",
            "matplotlib": "matplotlib",
        },
    }
    (tmp_path / "configs" / "paths.yaml").write_text(
        yaml.safe_dump(paths_cfg), encoding="utf-8"
    )

    for name, device, vram in (("rtx3070_8gb", "cuda", 8), ("cpu", "cpu", 0)):
        profile_cfg = {
            "name": name,
            "description": f"Test profile {name}",
            "device": device,
            "vram_gb": vram,
            "unified_memory": False,
            "precision": {
                "amp": device == "cuda",
                "amp_dtype": "float16" if device == "cuda" else "float32",
                "bf16_supported": device == "cuda",
                "tf32": device == "cuda",
            },
            "dataloader": {
                "num_workers": 2,
                "pin_memory": device == "cuda",
                "persistent_workers": False,
                "prefetch_factor": 2,
            },
            "batch_sizes": {"classification": 64 if device == "cuda" else 16},
            "memory": {"empty_cache_between_models": device == "cuda"},
            "export": {"tensorrt_preferred": False, "onnx_opset": 17},
        }
        (profiles_dir / f"{name}.yaml").write_text(
            yaml.safe_dump(profile_cfg), encoding="utf-8"
        )
    return tmp_path


@pytest.fixture(autouse=True)
def _clean_cvwb_env(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = [
        "CVWB_ROOT",
        "CVWB_PROFILE",
        *ENV_VAR_PATH_KEYS.values(),
        "TORCH_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TIMM_CACHE_DIR",
        "YOLO_CONFIG_DIR",
        "FIFTYONE_DATABASE_DIR",
        "FIFTYONE_DATASET_ZOO_DIR",
        "FIFTYONE_MODEL_ZOO_DIR",
        "MPLCONFIGDIR",
    ]
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    previous_roots = set(_BOOTSTRAPPED_ROOTS)
    reset_bootstrap_state()
    yield
    _BOOTSTRAPPED_ROOTS.clear()
    _BOOTSTRAPPED_ROOTS.update(previous_roots)


def test_default_relative_paths_resolve_from_repo_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_temp_repo(tmp_path)
    nested_nb_dir = repo / "notebooks" / "01_convolution"
    nested_nb_dir.mkdir(parents=True)
    monkeypatch.setenv("CVWB_ROOT", str(repo))
    monkeypatch.chdir(nested_nb_dir)

    cfg = load_config(apply_env=False)

    assert cfg.repo_root == repo.resolve()
    assert cfg.paths.data_root == (repo / "datasets").resolve()
    assert cfg.paths.model_root == (repo / "model_zoo" / "weights").resolve()
    assert cfg.paths.runs_root == (repo / "runs").resolve()
    assert cfg.paths.cache_root == (repo / "runs" / "cache").resolve()

    assert cfg.paths.torch_home == (repo / "model_zoo" / "weights" / "torch").resolve()
    assert cfg.paths.hf_home == (repo / "model_zoo" / "weights" / "huggingface").resolve()
    assert cfg.paths.hf_hub_cache == (repo / "model_zoo" / "weights" / "huggingface" / "hub").resolve()
    assert cfg.paths.timm_cache_dir == (repo / "model_zoo" / "weights" / "timm").resolve()
    assert cfg.paths.ultralytics_weights_dir == (repo / "model_zoo" / "weights" / "ultralytics").resolve()
    assert cfg.paths.fiftyone_model_zoo_dir == (repo / "model_zoo" / "weights" / "fiftyone").resolve()

    assert cfg.paths.yolo_config_dir == (repo / "runs" / "cache" / "ultralytics").resolve()
    assert cfg.paths.fiftyone_database_dir == (repo / "runs" / "cache" / "fiftyone" / "db").resolve()
    assert cfg.paths.matplotlib_config_dir == (repo / "runs" / "cache" / "matplotlib").resolve()

    assert cfg.paths.fiftyone_dataset_zoo_dir == (repo / "datasets" / "fiftyone_zoo").resolve()


def test_find_repo_root_prefers_cvwb_root_then_module_over_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    foreign_repo = _make_temp_repo(tmp_path / "other_checkout")
    real_repo = find_repo_root(Path(__file__).resolve())
    monkeypatch.chdir(foreign_repo)

    assert find_repo_root() == real_repo

    monkeypatch.setenv("CVWB_ROOT", str(foreign_repo))
    assert find_repo_root() == foreign_repo.resolve()


def test_local_yaml_and_env_var_override_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_temp_repo(tmp_path)
    local_override = {
        "default_profile": "cpu",
        "paths": {
            "data_root": "./custom_data",
            "runs_root": "./custom_runs",
        },
    }
    (repo / "configs" / "paths.local.yaml").write_text(
        yaml.safe_dump(local_override), encoding="utf-8"
    )

    env_data_dir = tmp_path / "external_datasets"
    monkeypatch.setenv("CVWB_DATA_ROOT", str(env_data_dir))
    monkeypatch.setenv("CVWB_MODEL_ROOT", "./alt_weights")
    monkeypatch.setenv("CVWB_CACHE_ROOT", "./alt_cache")

    cfg = load_config(repo_root=repo, apply_env=False)

    assert cfg.profile.name == "cpu"
    assert cfg.paths.data_root == env_data_dir.resolve()
    assert cfg.paths.fiftyone_dataset_zoo_dir == (env_data_dir / "fiftyone_zoo").resolve()
    assert cfg.paths.runs_root == (repo / "custom_runs").resolve()
    assert cfg.paths.model_root == (repo / "alt_weights").resolve()
    assert cfg.paths.torch_home == (repo / "alt_weights" / "torch").resolve()
    assert cfg.paths.hf_hub_cache == (repo / "alt_weights" / "huggingface" / "hub").resolve()
    assert cfg.paths.timm_cache_dir == (repo / "alt_weights" / "timm").resolve()
    assert cfg.paths.cache_root == (repo / "alt_cache").resolve()
    assert cfg.paths.fiftyone_database_dir == (repo / "alt_cache" / "fiftyone" / "db").resolve()
    assert cfg.paths.yolo_config_dir == (repo / "alt_cache" / "ultralytics").resolve()


def test_bootstrap_sets_all_cache_env_vars_and_creates_dirs(tmp_path: Path) -> None:
    repo = _make_temp_repo(tmp_path)

    cfg = bootstrap(repo_root=repo, create_dirs=True, add_repo_to_sys_path=False)

    expected = {
        "TORCH_HOME": cfg.paths.torch_home,
        "HF_HOME": cfg.paths.hf_home,
        "HF_HUB_CACHE": cfg.paths.hf_hub_cache,
        "TIMM_CACHE_DIR": cfg.paths.timm_cache_dir,
        "YOLO_CONFIG_DIR": cfg.paths.yolo_config_dir,
        "FIFTYONE_DATABASE_DIR": cfg.paths.fiftyone_database_dir,
        "FIFTYONE_DATASET_ZOO_DIR": cfg.paths.fiftyone_dataset_zoo_dir,
        "FIFTYONE_MODEL_ZOO_DIR": cfg.paths.fiftyone_model_zoo_dir,
        "MPLCONFIGDIR": cfg.paths.matplotlib_config_dir,
    }
    for env_key, expected_path in expected.items():
        assert os.environ[env_key] == str(expected_path)
        assert expected_path.is_dir()


def test_bootstrap_warns_when_ml_libs_already_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_temp_repo(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))

    with pytest.warns(RuntimeWarning, match="already imported.*transformers"):
        bootstrap(repo_root=repo, create_dirs=False, add_repo_to_sys_path=False)


def test_bootstrap_does_not_warn_on_repeat_call_after_clean_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_temp_repo(tmp_path)
    for mod in CACHE_SENSITIVE_MODULES:
        monkeypatch.delitem(sys.modules, mod, raising=False)

    bootstrap(repo_root=repo, create_dirs=False, add_repo_to_sys_path=False)
    assert is_bootstrapped(repo) is True

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bootstrap(repo_root=repo, create_dirs=False, add_repo_to_sys_path=False)
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []


def test_resolve_device_warns_on_explicit_cuda_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert resolve_device("auto") == "cpu"
    assert resolve_device("cpu") == "cpu"

    with pytest.warns(RuntimeWarning, match="falling back to 'cpu'"):
        assert resolve_device("cuda") == "cpu"


def test_real_repo_profiles_and_defaults() -> None:
    repo_root = find_repo_root(Path(__file__).resolve())
    profiles = list_profiles(repo_root)
    assert set(profiles) >= {
        "rtx3070_8gb",
        "cpu",
        "rtx4070_laptop",
        "colab",
        "jetson_orin_nano",
    }

    for prof_name in profiles:
        prof = load_profile(prof_name, repo_root=repo_root)
        assert prof.name == prof_name
        assert prof.num_workers >= 1
        assert "classification" in prof.batch_sizes

    rtx3070 = load_profile("rtx3070_8gb", repo_root=repo_root)
    assert rtx3070.num_workers == 2
    assert rtx3070.persistent_workers is False

    cfg = load_config(repo_root=repo_root, apply_env=False)
    assert cfg.paths.data_root == (repo_root / "datasets").resolve()
    assert cfg.paths.model_root == (repo_root / "model_zoo" / "weights").resolve()
    assert cfg.paths.runs_root == (repo_root / "runs").resolve()
    assert cfg.paths.cache_root == (repo_root / "runs" / "cache").resolve()
    assert cfg.paths.torch_home.is_relative_to(cfg.paths.model_root)
    assert cfg.paths.hf_hub_cache.is_relative_to(cfg.paths.model_root)
    assert cfg.paths.timm_cache_dir.is_relative_to(cfg.paths.model_root)
    assert cfg.paths.fiftyone_database_dir.is_relative_to(cfg.paths.cache_root)
    assert cfg.paths.yolo_config_dir.is_relative_to(cfg.paths.cache_root)
    assert cfg.paths.fiftyone_dataset_zoo_dir.is_relative_to(cfg.paths.data_root)


def test_unknown_profile_raises_file_not_found(tmp_path: Path) -> None:
    repo = _make_temp_repo(tmp_path)
    with pytest.raises(FileNotFoundError, match="Unknown hardware profile"):
        load_config(profile="nonexistent_gpu", repo_root=repo, apply_env=False)
