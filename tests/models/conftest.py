"""Shared fixtures: every model test runs with network access blocked."""

import socket

import pytest
from runtime_doubles import (
    CATALOG,
    CONFIG_TEXT,
    MODEL_ID,
    Behavior,
    OfflineModules,
    build_runtime,
)
from synthetic_models import REV_A, REV_B, make_snapshot

import src.models.provider as provider_module
from src.models import AttentionImplementation, LocalExecutionConfig, LocalModelProvider, Precision


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access is not allowed in model tests")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def offline(monkeypatch):
    modules = OfflineModules(monkeypatch)
    modules.install()
    return modules


@pytest.fixture
def behavior(monkeypatch, offline):
    b = Behavior()
    runtime = build_runtime(b)
    b.runtime_loads = 0
    b.offline = offline

    def load():
        b.runtime_loads += 1
        return runtime

    monkeypatch.setattr(provider_module, "_load_runtime", load)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return b


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    make_snapshot(root, MODEL_ID, REV_A, config_text=CONFIG_TEXT)
    make_snapshot(root, "org/model-b", REV_B)
    return root


@pytest.fixture
def provider(cache):
    return LocalModelProvider(CATALOG, LocalExecutionConfig(cache, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
