"""Standalone upstream routes plus shared no-timeout adaptation and read-only diagnostics."""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from ThunderAgent import Config, MultiBackendRouter, register_routes, set_config
from thunderagent_controller_mod.upstream.resume_timeout import install_resume_timeout
from thunderagent_controller_mod.upstream.transport import configure_transport
from thunderagent_controller_mod.upstream.diagnostics import (
    register_scheduler_diagnostics,
)
import uvicorn

backends = os.environ["BACKENDS"].split(",")
config = Config(
    backends=backends,
    router_mode="tr",
    backend_type="vllm",
    scheduler_interval=1,
    metrics_interval=1,
    metrics_enabled=True,
)
set_config(config)
router = MultiBackendRouter(backends, scheduling_enabled=True, scheduler_interval=1)
resume = install_resume_timeout(router, -1)


@asynccontextmanager
async def lifecycle(app):
    await configure_transport(router)
    await router.start()
    try:
        assert all(
            b.cache_config.total_tokens_capacity == 32768
            for b in router.backends.values()
        )
        yield
    finally:
        await router.stop()


app = FastAPI(lifespan=lifecycle)
register_routes(app, router, config)
register_scheduler_diagnostics(app, router)
uvicorn.run(app, host="0.0.0.0", port=int(os.environ["PORT"]), access_log=False)
