"""Score a policy that runs on another machine. Only the policy is there.

``vuer-lab act`` serves a policy file, and ``RemotePolicy`` uses it in an evaluation. The
simulation, the ledger and the verdict stay with the evaluator.

One connection is one evaluation. The first message carries the token. After it, whoever
connected, the evaluator asks and the policy's side answers, in the MessagePack format of
``vuer_env``:

- ``start`` with ``instruction``, ``action_space``, ``observation_space``, ``step_s`` and
  ``answer_s``: a new episode. The answer says that the policy is ready.
- ``act`` with ``observation``, what the policy may see. The answer has the ``action``.
- ``end``: the episode is over. It does not say how it went.

An answer is ``{"v", "id", "ok": true, "result"}``, or ``{"v", "id", "ok": false, "error"}``
when the policy failed. ``"stop": true`` beside the error means that no policy can run there.
"""

import asyncio
import hmac
import math
import os
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from vuer_env.client import _SameOriginConnect
from vuer_env.core._factory import _env_setting
from vuer_env.protocol import (
    MAX_ARRAY_MESSAGE_BYTES,
    MAX_MESSAGE_BYTES,
    VERSION,
    ProtocolError,
    RemoteError,
    decode,
    encode,
    plain,
)
from vuer_env.sync import _LoopThread
from websockets.asyncio.server import serve
from websockets.exceptions import (
    ConnectionClosed,
    InvalidHandshake,
    InvalidStatus,
)

from .policy_process import _TEXT, PolicyError, PolicyProcess

LOOPBACK = ("127.0.0.1", "::1", "localhost")
REJECTED, BUSY = "Authentication rejected", "Busy with another evaluation"
# A step of a slow simulation may keep this process from answering a ping.
LINK = {"compression": None, "close_timeout": 1, "ping_timeout": 60}


def _token_for(url):
    """The token of the environment, unless it was set there for another address."""
    for prefix in ("VUER_ENV", "DL_ENV"):
        if os.getenv(f"{prefix}_URI") in (None, "", url):
            if token := os.getenv(f"{prefix}_TOKEN"):
                return token
    raise ValueError(
        "Set VUER_ENV_TOKEN to the token of the policy's server. "
        "A token beside a VUER_ENV_URI with another address is not used"
    )


class RemotePolicy:
    """A policy that ``vuer-lab act`` serves. Use it where a ``PolicyProcess`` goes.

    ``load_s`` limits the time to connect, and the time to build the policy for an
    episode. ``answer_s`` limits the time for each action. A lost connection, a late
    answer and an invalid one raise ``PolicyError``, and the next episode connects again.

    The token comes from ``VUER_ENV_TOKEN``. ``name`` is the address without anything that
    could be a secret. ``close()`` it after the last episode.
    """

    def __init__(self, url, *, load_s=60.0, answer_s=20.0):
        try:
            parts = urlsplit(url)
            host, port = parts.hostname, parts.port
        except ValueError:
            host = None  # the parser's own words could repeat a password
        if not host or parts.scheme not in ("ws", "wss") or parts.fragment:
            raise ValueError("Expected an address such as wss://HOST:8768")
        if parts.scheme == "ws" and host not in LOOPBACK:
            raise ValueError(f"Use wss:// to reach {host}: ws:// is for this machine")
        for name, seconds in (("load_s", load_s), ("answer_s", answer_s)):
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"{name} must be positive and finite")
        shown = f"[{host}]" if ":" in host else host
        self.name = shown if port is None else f"{shown}:{port}"
        self.load_s, self.answer_s = load_s, answer_s
        self._url, self._token = url, _token_for(url)
        self._loop = self._link = self._start = None
        self._number = 0

    def prepare(self, env):
        """Take from ``env`` what the policy is told at the start of an episode."""
        from .agents import instruction
        from .handout import check_instruction
        from .policy import policy_observation

        host = getattr(env, "unwrapped", env)
        provider = getattr(host, "task_provider", None)
        if folder := getattr(provider, "folder", None):
            check_instruction(folder)
        seen = env.observation_space
        self._start = {
            "instruction": instruction(env),
            "action_space": env.action_space.describe(),
            "observation_space": policy_observation(seen, seen).describe(),
            "step_s": host.cfg.scene.step_dt,
            "answer_s": self.answer_s,
        }

    def connect(self):
        """Connect, or raise ``ConnectionError`` if that is impossible for ``load_s``."""
        if self._link is not None and self._link.close_code is None:
            return
        self.close()
        self._loop = _LoopThread()
        try:
            self._link = self._loop.call(self._connect())
        except BaseException:
            self.close()
            raise

    async def _connect(self):
        deadline = time.monotonic() + self.load_s
        while True:
            left = max(0.1, deadline - time.monotonic())
            try:
                async with asyncio.timeout(left):
                    return await self._authenticate()
            except RemoteError as error:  # a wrong token, or a redirect elsewhere
                if str(error) != BUSY:
                    raise self._unreachable(error) from None
                why = error
            except ssl.SSLError as error:
                raise self._unreachable(error) from None
            except InvalidStatus as error:
                if error.response.status_code < 500:
                    raise self._unreachable(error) from None
                why = error
            except TimeoutError:
                why = "no answer"
            except (OSError, InvalidHandshake, ConnectionClosed) as error:
                why = error
            if time.monotonic() + 0.5 > deadline:
                raise self._unreachable(why) from None
            await asyncio.sleep(0.5)

    def _unreachable(self, why):
        return ConnectionError(f"Cannot use the policy at {self.name}: {why}")

    async def _authenticate(self):
        link = await _SameOriginConnect(
            self._url, max_size=MAX_MESSAGE_BYTES, proxy=None, **LINK
        )
        try:
            args = {"token": self._token}
            await link.send(encode({"v": VERSION, "id": 0, "op": "auth", "args": args}))
            answer = decode(await link.recv())
            if answer.get("id") != 0 or answer.get("ok") is not True:
                raise RemoteError(BUSY if answer.get("error") == BUSY else REJECTED)
        except ProtocolError:
            await link.close()
            raise RemoteError("it does not speak this protocol") from None
        except BaseException:
            await link.close()
            raise
        return link

    def __enter__(self):
        if self._start is None:
            raise RuntimeError(
                "Call prepare(env) first, or use policy_for(env, policy)"
            )
        self.connect()
        self._ask("start", self._start, self.load_s)
        return self

    def __call__(self, observation):
        if self._link is None:
            raise RuntimeError("The policy is not running. Use it in a with block")
        answer = self._ask("act", {"observation": observation}, self.answer_s)
        return answer.get("action")

    def __exit__(self, kind, *_):
        if self._link is None:
            return
        if kind is not None and not issubclass(kind, PolicyError):
            self.close()
            return
        with suppress(PolicyError):  # the episode is over, so this cannot change it
            self._ask("end", {}, self.answer_s)

    def _ask(self, op, args, seconds):
        # Encoded before anything is sent: data that cannot cross is the caller's mistake.
        args = plain(args, arrays=True)
        self._number += 1
        frame = {"v": VERSION, "id": self._number, "op": op, "args": args}
        try:
            answer = self._loop.call(
                self._exchange(encode(frame, arrays=True), self._number, seconds)
            )
        except PolicyError:
            self.close()  # a late answer must not be taken for the next one
            raise
        if answer["ok"]:
            return answer["result"]
        # The other side knows the token. Nothing it says may carry it into a ledger.
        said = str(answer.get("error")).replace(self._token, "***")[: 2 * _TEXT]
        if answer.get("stop") is True:
            raise self._unreachable(said)
        raise PolicyError(said)

    async def _exchange(self, frame, number, seconds):
        try:
            async with asyncio.timeout(seconds):
                await self._link.send(frame)
                data = await self._link.recv()
        except TimeoutError:
            raise PolicyError(f"The policy took longer than {seconds:g} s") from None
        except ConnectionClosed as error:
            if error.sent is not None and error.sent.code == 1009:
                raise PolicyError("The policy sent too much") from None
            raise PolicyError("The connection to the policy was lost") from None
        try:
            answer = decode(data, arrays=True)
            if answer.get("id") != number or type(answer.get("ok")) is not bool:
                raise ProtocolError("not an answer to the question")
            if answer["ok"] and not isinstance(answer.get("result"), dict):
                raise ProtocolError("an answer without a result")
        except Exception as error:  # whatever it sent, it is the policy's fault
            raise PolicyError(f"The policy sent something invalid: {error}") from None
        return answer

    def close(self):
        """Leave the policy's server, which is then free for another evaluation."""
        link, loop, self._link, self._loop = self._link, self._loop, None, None
        if loop is None:
            return
        try:
            if link is not None:
                with suppress(Exception):
                    loop.call(link.close(), 5)
        finally:
            loop.close()


# The policy's side.


def serve_policy(file, *, token, inputs=None, host="127.0.0.1", port=8768, tls=None):
    """Return an async server context that lets one evaluation at a time use a policy.

    Every episode gets a new ``PolicyProcess``, as in an evaluation on one machine.
    ``inputs`` are what the policy is built from.
    """
    if not token:
        raise ValueError("Set VUER_ENV_TOKEN or DL_ENV_TOKEN")
    if tls is None and host not in LOOPBACK:
        raise ValueError("Supply TLS when listening outside loopback")
    make = partial(PolicyProcess, file, inputs=inputs)
    make()  # says now what is wrong with the names of the inputs
    for path in (file, *(v for v in (inputs or {}).values() if isinstance(v, Path))):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Expected a file at {path}")
    pool = ThreadPoolExecutor(1)  # a policy blocks, and pings need an answer meanwhile
    busy = False

    async def handler(link):
        nonlocal busy
        admitted = False
        try:
            frame = decode(await asyncio.wait_for(link.recv(), 2.0))
            if refusal := _refuse(frame, token) or (BUSY if busy else None):
                await _reply(link, 0, ok=False, error=refusal)
                return
            busy = admitted = True
            await _reply(link, 0, ok=True, result={})
            await _answer(link, make, pool)
        except (ConnectionClosed, TimeoutError):
            pass
        except (ProtocolError, ValueError, TypeError):
            await link.close(code=1008, reason="Invalid request")
        finally:
            if admitted:
                busy = False

    return serve(
        handler, host, port, ssl=tls, max_size=MAX_ARRAY_MESSAGE_BYTES, max_queue=4, **LINK
    )  # fmt: skip


def _refuse(frame, token):
    args = frame.get("args")
    supplied = args.get("token") if isinstance(args, dict) else None
    known = isinstance(supplied, str) and hmac.compare_digest(
        supplied.encode(), token.encode()
    )
    if frame.get("id") != 0 or frame.get("op") != "auth" or not known:
        return REJECTED
    return None


async def _reply(link, number, **answer):
    await link.send(encode({"v": VERSION, "id": number, **answer}, arrays=True))


async def _answer(link, make, pool):
    """Answer the evaluator's questions until it leaves."""
    policy = None
    try:
        async for data in link:
            frame = decode(data, arrays=True)
            number, op, args = (frame.get(key) for key in ("id", "op", "args"))
            if type(number) is not int or not isinstance(args, dict):
                raise ProtocolError("Expected a question")
            if op == "start":
                if policy is not None:  # it broke, so its episode had no end
                    await _run(link, pool, policy, policy.close)
                policy = make()
                if text := args.get("instruction"):
                    policy.offers = {"instruction": text}
                work = policy.__enter__
            elif op == "act" and policy is not None:
                work = partial(policy, args.get("observation"))
            elif op == "end" and policy is not None:
                work = policy.close
            else:
                raise ProtocolError(f"Cannot {op!r} now")
            try:
                value = await _run(link, pool, policy, work)
            except PolicyError as error:
                await _reply(link, number, ok=False, error=str(error))
            except (RuntimeError, ValueError, OSError) as error:  # not its fault
                await _reply(link, number, ok=False, error=str(error), stop=True)
            else:
                result = {"action": value} if op == "act" else {}
                await _reply(link, number, ok=True, result=result)
            if op == "end":
                policy = None
    finally:
        if policy is not None:
            policy.close()


async def _run(link, pool, policy, work):
    """Run what blocks beside the connection, and end the policy if the evaluator leaves."""
    task = asyncio.get_running_loop().run_in_executor(pool, work)
    gone = asyncio.ensure_future(link.wait_closed())
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        gone.cancel()
        while not task.done():
            policy.kill()
            await asyncio.wait({task}, timeout=0.05)
    return task.result()


def run_act(args):
    """Run ``vuer-lab act``: serve a policy file until the process is stopped."""
    if args.policy.suffix != ".py":
        raise ValueError("act takes a .py policy file")
    if bool(args.cert) != bool(args.key):
        raise ValueError("Pass both --cert and --key for TLS")
    tls = None
    if args.cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(args.cert, args.key)

    async def run():
        server = serve_policy(
            args.policy, token=_env_setting("TOKEN"), inputs=dict(args.input),
            host=args.host, port=args.port, tls=tls,
        )  # fmt: skip
        async with server:
            kind = "wss" if tls else "ws"
            print(f"{args.policy} acts on {kind}://{args.host}:{args.port}", flush=True)
            await asyncio.Future()

    with suppress(KeyboardInterrupt):
        asyncio.run(run())
