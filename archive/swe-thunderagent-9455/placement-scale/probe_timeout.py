import asyncio
from ray.llm._internal.serve.core.ingress.ingress import (
    DEFAULT_LLM_ROUTER_HTTP_TIMEOUT,
    router_request_timeout,
)


async def main():
    print("effective timeout:", DEFAULT_LLM_ROUTER_HTTP_TIMEOUT)
    try:
        async with router_request_timeout(DEFAULT_LLM_ROUTER_HTTP_TIMEOUT):
            await asyncio.sleep(0.02)
    except Exception as exc:
        print(type(exc).__name__, getattr(exc, "status_code", None))
        assert getattr(exc, "status_code", None) == 408
    else:
        raise AssertionError("expected current Ray 2.60 behavior")


asyncio.run(main())
