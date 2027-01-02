"""Unit tests for EVAL_ADMIN_EMAILS guard on POST /api/eval/run."""

from unittest.mock import patch

import pytest


async def _run(client, token):
    with patch("src.evaluation.ragas_eval.run_evaluation") as run:
        resp = await client.post(
            "/api/eval/run", headers={"Authorization": f"Bearer {token}"}
        )
    return resp, run


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [None, "", " , "])
async def test_eval_run_forbidden_when_allowlist_empty(client, auth_token, monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("EVAL_ADMIN_EMAILS", raising=False)
    else:
        monkeypatch.setenv("EVAL_ADMIN_EMAILS", raw)
    resp, run = await _run(client, auth_token)
    assert resp.status_code == 403
    run.assert_not_called()


@pytest.mark.asyncio
async def test_eval_run_allowed_for_listed_admin(client, auth_token, monkeypatch):
    monkeypatch.setenv("EVAL_ADMIN_EMAILS", "other@hermes.dev, CI@hermes.dev")
    resp, run = await _run(client, auth_token)
    assert resp.status_code == 200
    assert resp.json()["status"] == "started"
    run.assert_called_once()


@pytest.mark.asyncio
async def test_eval_run_forbidden_for_non_admin(client, auth_token, monkeypatch):
    monkeypatch.setenv("EVAL_ADMIN_EMAILS", "admin@hermes.dev")
    # auth_token is ci@hermes.dev — not admin
    resp = await client.post(
        "/api/eval/run",
        headers={"Authorization": f"Bearer {auth_token}"},
    )
    assert resp.status_code == 403
