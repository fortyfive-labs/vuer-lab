"""Programs that run a model in a loop and call tools for it.

A harness is an async function ``(model, instruction, tools)``. ``tools`` has the tools by
name: async functions with typed keyword arguments and a description. What it returns goes
into the trial as ``agent``. It raises if the model could not run, which is no result of the
task. Give one of these names, or your own function, as ``harness=``.
"""

import asyncio
import base64
import contextlib
import functools
import json
import os
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory

from .agentic import without_images

ROLE = (
    "You control a robot with the tools of the server `robot`. Do the task, look at the "
    "scene before you decide, and end with one short sentence on what you did."
)
# What a login needs. The other variables of Claude Code are of a session around it.
LOGIN = ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_USE_")


async def claude_code(model: str, instruction: str, tools) -> dict:
    """Claude Code, in an empty folder, with these tools and no others."""
    if shutil.which("claude") is None:
        raise RuntimeError(
            "The harness claude-code needs the command `claude` and a login"
        )
    env = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(LOGIN) or not name.startswith("CLAUDE")
    }
    async with served(tools) as url:
        config = {"mcpServers": {"robot": {"type": "http", "url": url}}}
        options = {
            "--model": model,
            "--system-prompt": ROLE,
            "--tools": "",
            "--allowedTools": "mcp__robot",
            "--mcp-config": json.dumps(config),
            "--setting-sources": "",
            "--output-format": "json",
        }
        words = [word for option in options.items() for word in option]
        with TemporaryDirectory() as empty:
            process = await asyncio.create_subprocess_exec(
                "claude", "-p", instruction, *words,
                "--strict-mcp-config", "--no-session-persistence",
                cwd=empty, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )  # fmt: skip
            try:
                out, err = await process.communicate()
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
    if process.returncode:
        raise RuntimeError(f"claude could not run: {(err or out).decode()[-400:]}")
    said = json.loads(out)
    return {
        "said": said.get("result"),
        "turns": said.get("num_turns"),
        "seconds": said.get("duration_ms", 0) / 1000,
        "usd": said.get("total_cost_usd"),
    }


HARNESSES = {"claude-code": claude_code}


@contextlib.asynccontextmanager
async def served(tools):
    """The address of an MCP server on this computer that has these tools."""
    try:
        import uvicorn
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ImageContent, TextContent
    except ImportError as error:
        raise RuntimeError(
            "Install vuer-lab[agentic] to give tools to a harness"
        ) from error

    class Server(uvicorn.Server):
        """Leaves Ctrl-C to the program around it. With handlers of its own, one server
        that ends would also end the answers of all others in this process."""

        @contextlib.contextmanager
        def capture_signals(self):
            yield

    def seen(tool):
        """The same tool. Its images come after the text, which has their names."""

        @functools.wraps(tool)
        async def call(**arguments):
            answer, images = without_images(await tool(**arguments))
            if not images:
                return answer
            files = (base64.b64encode(image.png).decode() for image in images)
            return [
                TextContent(type="text", text=json.dumps(answer)),
                *(
                    ImageContent(type="image", data=data, mimeType="image/png")
                    for data in files
                ),
            ]

        return call

    server = FastMCP("robot", log_level="WARNING")
    for name, tool in vars(tools).items():
        server.add_tool(seen(tool), name=name, structured_output=False)
    with socket.create_server(("127.0.0.1", 0)) as door:
        app = server.streamable_http_app()
        web = Server(
            uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
        )
        serving = asyncio.create_task(web.serve(sockets=[door]))
        try:
            while not web.started:
                if serving.done():
                    serving.result()
                    raise RuntimeError("The server for the tools ended at once")
                await asyncio.sleep(0.02)
            yield f"http://127.0.0.1:{door.getsockname()[1]}/mcp"
        finally:
            web.should_exit = True
            await serving
