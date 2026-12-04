"""Expose four model route prefixes to both benchmark arms using an identical streaming hop."""

import sys
from aiohttp import ClientSession, ClientTimeout, web

endpoints = sys.argv[1:]
assert len(endpoints) == 4 and len(set(endpoints)) == 4


async def setup(app):
    async with ClientSession(
        timeout=ClientTimeout(total=None), auto_decompress=False
    ) as client:
        app["client"] = client
        yield


async def forward(request):
    base = endpoints[int(request.match_info["slot"])]
    path = request.match_info["path"]
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() in {"accept", "content-type", "authorization"}
    }
    async with request.app["client"].request(
        request.method,
        f"{base}/{path}",
        params=request.query,
        headers=headers,
        data=await request.read(),
    ) as source:
        response = web.StreamResponse(
            status=source.status, headers={"Content-Type": source.content_type}
        )
        await response.prepare(request)
        async for chunk in source.content.iter_any():
            await response.write(chunk)
        await response.write_eof()
        return response


app = web.Application(client_max_size=16 * 1024**2)
app.cleanup_ctx.append(setup)
app.router.add_route("*", "/model-{slot:[0-3]}/{path:.*}", forward)
web.run_app(app, host="0.0.0.0", port=18080, access_log=None)
