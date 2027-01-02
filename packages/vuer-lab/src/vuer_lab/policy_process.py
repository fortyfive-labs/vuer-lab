"""Run a policy apart from the simulation and the verifier, in its own process.

Only data crosses between the two: numbers, strings, arrays, lists and dicts, in
the format that ``vuer_env`` uses for remote environments. Nothing the policy
sends can run code in the scorer.

When the scorer is root on Linux, the policy runs as a user without rights.
Otherwise it is only kept out of the scorer's memory.
"""

import math
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from contextlib import suppress
from functools import cache
from itertools import count
from pathlib import Path

from vuer_env.protocol import MAX_MESSAGE_BYTES, VERSION, decode, encode, plain

_SIZE = struct.Struct("<I")
_TEXT = 2000  # how much of the policy's own words an error repeats
# Everything else in the environment, such as a token, stays with the scorer.
_ENV = (
    "PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "PYTHONWARNINGS",
    "CUDA_VISIBLE_DEVICES", "MUJOCO_GL", "OMP_NUM_THREADS",
)  # fmt: skip


class PolicyError(RuntimeError):
    """The policy failed: it raised, ended, was too slow or sent something invalid."""


class PolicyProcess:
    """Use as ``with PolicyProcess("policy.py") as policy: action = policy(observation)``.

    The file defines ``Policy``. It is built as ``Policy(**inputs)`` and then called
    with one observation at a time. A ``Path`` in ``inputs`` is a file or a folder: the
    policy gets a copy and receives the path of that copy. A ``mujoco.MjModel`` arrives
    as a copy of the model. Other inputs arrive as data.

    ``load_s`` limits the time to import and build the policy, ``answer_s`` the time
    for each action. ``user`` is the numeric ID that the policy gets when the scorer
    is root. All programs of that user are ended with the policy, so give policies
    that run at the same time different ones.

    Each ``with`` starts a new process, so one object can serve many episodes. What is
    in ``offers`` reaches only a ``Policy`` that has an argument of that name.
    """

    def __init__(self, file, *, inputs=None, load_s=60.0, answer_s=20.0, user=10001):
        if os.name != "posix":
            raise RuntimeError(
                "PolicyProcess needs Linux or macOS. On Windows, use WSL or a container"
            )
        inputs = dict(inputs or {})
        if not all(isinstance(key, str) and key.isidentifier() for key in inputs):
            raise ValueError("inputs must be named like the arguments of Policy")
        for name, seconds in (("load_s", load_s), ("answer_s", answer_s)):
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if type(user) is not int or user < 1:
            raise ValueError("user must be a numeric user ID other than root's")
        self.file = Path(file)
        self.inputs = inputs
        self.offers = {}
        self.load_s, self.answer_s, self.user = load_s, answer_s, user
        self._folder = self._process = self._socket = self._output = None
        self._end = None  # as root: what ends the user's programs

    def __enter__(self):
        if self._folder is not None:
            raise RuntimeError("This policy is already running")
        if str(self.file).split(":")[0] in ("nop", "oracle") and not self.file.exists():
            raise ValueError(
                f"Use policy_for(env, {str(self.file)!r}) to run this agent"
            )
        self._root = _separate_user()
        if self._root:
            self.user = _free_user(self.user)
        self._folder = Path(tempfile.mkdtemp(prefix="policy-"))
        try:
            if self._root:
                try:
                    self._end = _End(self.user)
                except OSError as error:
                    raise RuntimeError(self._cannot_start(error)) from error
            self._start()
            try:
                self._ask(None, self.load_s)
            except PolicyError as error:  # the policy's code has not run yet
                raise RuntimeError(self._cannot_start(error)) from error
            self._ask(self._given, self.load_s)
        except BaseException:
            with suppress(PolicyError):  # the first reason counts
                self.close()
            raise
        return self

    def __call__(self, observation):
        if self._socket is None:
            raise RuntimeError("The policy is not running. Use it in a with block")
        try:
            return self._ask({"observation": observation}, self.answer_s).get("action")
        except PolicyError:
            with suppress(PolicyError):
                self.close()  # a late answer must not be taken for the next one
            raise

    def __exit__(self, kind, *_):
        try:
            self.close()
        except PolicyError:
            if kind is None:  # an error of the simulation must stay one
                raise

    def _start(self):
        folder, home = self._folder, self._folder / "home"
        home.mkdir()
        _copy(self.file, folder / "policy.py")
        self._given = {"inputs": {}, "files": {}, "models": {}, "offers": self.offers}
        for key, value in self.inputs.items():
            kind = "models" if _is_mujoco_model(value) else "files"
            if kind == "files" and not isinstance(value, Path):
                self._given["inputs"][key] = value
                continue
            name = value.name if kind == "files" else "model.mjb"
            copy = folder / "inputs" / key / name
            copy.parent.mkdir(parents=True)
            if kind == "files":
                _copy_all(value, copy)
            else:
                import mujoco

                mujoco.mj_saveModel(value, str(copy), None)
            self._given[kind][key] = str(copy)
        who, limited = {}, ""
        if self._root:
            for path in (folder, *folder.rglob("*")):
                path.chmod(0o755 if path.is_dir() else 0o644)
            os.chown(home, self.user, self.user)
            who = {"user": self.user, "group": self.user, "extra_groups": []}
            limited = "limited"
        env = {key: os.environ[key] for key in _ENV if key in os.environ}
        env |= {"HOME": str(home), "TMPDIR": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
        if paths := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(
                map(os.path.abspath, paths.split(os.pathsep))
            )
        self._output = tempfile.TemporaryFile()
        self._socket, theirs = socket.socketpair()
        with theirs:
            try:
                self._process = subprocess.Popen(
                    [sys.executable, "-P", __file__, str(theirs.fileno()), limited],
                    cwd=folder, env=env, pass_fds=[theirs.fileno()], start_new_session=True,
                    stdin=subprocess.DEVNULL, stdout=self._output, stderr=self._output, **who,
                )  # fmt: skip
            except OSError as error:
                raise RuntimeError(self._cannot_start(error)) from error

    def _cannot_start(self, error):
        text = f"Cannot start a process for the policy: {error}"
        if _is_root():
            text += (
                f"\nUser {self.user} must be able to open Python, its packages "
                f"and {tempfile.gettempdir()}"
            )
        return text

    def _ask(self, message, seconds):
        # Encoded before anything is sent: data that cannot cross is the caller's mistake.
        frame = b"" if message is None else _frame(message)
        deadline = time.monotonic() + seconds
        try:
            self._socket.settimeout(seconds)
            self._socket.sendall(frame)
            (size,) = _SIZE.unpack(self._receive(_SIZE.size, deadline))
            if size > MAX_MESSAGE_BYTES:
                raise PolicyError("The policy sent too much")
            data = self._receive(size, deadline)
        except TimeoutError:
            raise PolicyError(f"The policy took longer than {seconds:g} s") from None
        except (EOFError, ConnectionError):
            raise PolicyError(self._ending()) from None
        try:
            answer = decode(data, arrays=True)
        except Exception as error:  # whatever it sent, it is the policy's fault
            raise PolicyError(f"The policy sent something invalid: {error}") from error
        if "error" in answer:
            raise PolicyError(
                f"The policy raised an error\n{str(answer['error'])[-_TEXT:]}"
            )
        return answer

    def _receive(self, size, deadline):
        data = bytearray()
        while len(data) < size:
            # One deadline for the whole answer, also when it arrives byte by byte.
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            self._socket.settimeout(left)
            part = self._socket.recv(min(size - len(data), 1 << 20))
            if not part:
                raise EOFError
            data += part
        return bytes(data)

    def _ending(self):
        try:
            code = self._process.wait(1)
        except subprocess.TimeoutExpired:
            return "The policy closed its connection"
        self._output.seek(max(0, self._output.seek(0, os.SEEK_END) - _TEXT))
        said = self._output.read().decode(errors="replace").strip()
        how = f"signal {-code}" if code < 0 else f"exit code {code}"
        return f"The policy's process ended with {how}" + (f"\n{said}" if said else "")

    def can_reach(self, files) -> list[tuple[str, Path, Path]]:
        """Which of these files the policy could read or replace, and by which path.

        A process tries it as the policy's user. ``"owns"`` names what the user owns of
        the path, ``"read"`` the file itself, and ``"replace"`` the file or the folder that
        the user may write to. Without root the policy is the same user as the scorer, so this is
        for a scorer that is root on Linux.
        """
        names = {os.fsencode(file): file for file in files}
        try:
            tried = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _REACH], cwd="/", input=b"\0".join(names),
                capture_output=True, user=self.user, group=self.user, extra_groups=[],
            )  # fmt: skip
        except OSError as error:
            raise RuntimeError(self._cannot_start(error)) from error
        if tried.returncode:
            raise RuntimeError(
                self._cannot_start(tried.stderr.decode(errors="replace"))
            )
        words = tried.stdout.split(b"\0")[:-1]
        return [
            (how.decode(), names[file], Path(os.fsdecode(place)))
            for how, file, place in zip(*[iter(words)] * 3, strict=True)
        ]

    def kill(self):
        """End the policy's process while another thread waits for its answer."""
        if (process := self._process) is not None:
            process.kill()

    def close(self):
        """End the policy, and everything its user still runs when the scorer is root.

        Raises ``PolicyError`` if something of the policy cannot be ended.
        """
        folder, self._folder = self._folder, None
        if folder is None:
            return
        try:
            if self._process is not None:
                try:
                    os.killpg(self._process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass  # nothing is left of its process group
                if self._end is None:
                    self._process.wait()
                else:
                    self._end.everything(self._process)
        finally:
            if self._end is not None:
                self._end.close()
            for item in (self._socket, self._output):
                if item is not None:
                    item.close()
            self._process = self._socket = self._output = self._end = None
            _remove(folder)


def _is_root():
    return sys.platform == "linux" and os.geteuid() == 0


def _separate_user():
    if _is_root():
        return True
    _warn_same_user()
    return False


@cache
def _warn_same_user():
    warnings.warn(
        "The policy runs as your own user. It is only kept out of the scorer's memory: "
        "it can read and change your files and leave programs running. "
        "To score a policy you do not trust, run the scorer as root in a Linux container.",
        stacklevel=4,
    )


def _is_mujoco_model(value):
    kind = type(value)  # looked up by name, because mujoco is optional
    return kind.__name__ == "MjModel" and kind.__module__.startswith("mujoco")


def _copy(source, target):
    # The scorer may read more than the policy. A link could name a file of the scorer.
    if source.is_symlink():
        raise ValueError(f"{source} is a link. Pass the file it points to")
    if not source.is_file():
        raise FileNotFoundError(f"Expected a file at {source}")
    shutil.copyfile(source, target)


def _copy_all(source, target):
    """Copy a file, or a folder without what Python has compiled in it."""
    if source.is_symlink() or not source.is_dir():
        return _copy(source, target)
    target.mkdir()
    for item in source.iterdir():
        if item.name != "__pycache__":
            _copy_all(item, target / item.name)


def _remove(folder):
    # Folders in folders, thousands deep, are too much for Python or for the number of
    # files that it may open.
    with suppress(RecursionError):
        shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        with suppress(OSError):  # no room for a program
            subprocess.run(["rm", "-rf", folder], stderr=subprocess.DEVNULL)


def _programs(user, *, ended=False):
    """The process IDs of everything this user runs.

    ``ended`` gives those of its programs that are over and wait for us to collect them.
    """
    found = []
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit():
            try:
                lines = (folder / "status").read_text(errors="replace").splitlines()
            except OSError:
                continue  # it has just gone
            status = dict(line.split(":\t", 1) for line in lines if ":\t" in line)
            state = status.get("State", "X")[0]
            # With its first thread over a program looks ended while the others still run.
            over = state in "ZX" and status.get("Threads", "1") in "01"
            ours = state == "Z" and int(status["PPid"]) == os.getpid()
            if (over and ours if ended else not over) and (
                str(user) in status["Uid"].split()
            ):
                found.append(int(folder.name))
    return found


_REACH = """
import os, stat, sys
known = {}

def holds(path):
    try:
        about = os.stat(path)
    except OSError:
        return ()
    if about.st_uid == os.getuid():  # who can open it, whatever its rights say now
        return ("owns",)
    if not stat.S_ISDIR(about.st_mode):
        return ("writes",) if os.access(path, os.W_OK) else ()
    if not os.access(path, os.W_OK | os.X_OK):
        return ()
    # In a sticky folder only the owner of a file may move it, but anybody can add one.
    return ("adds",) if about.st_mode & 0o1000 else ("adds", "writes")

def reach(file):
    path = file
    paths = [path]
    while len(path) > 1:
        path = os.path.dirname(path)
        paths.append(path)
    for path in paths:
        if path not in known:
            known[path] = holds(path)
        if "owns" in known[path]:
            return b"owns", path
    try:
        os.close(os.open(file, os.O_RDONLY | os.O_NONBLOCK))
        return b"read", file
    except OSError:
        pass
    for path in paths:
        if "writes" in known[path]:
            return b"replace", path
    if len(paths) > 1 and "adds" in known[paths[1]] and not os.path.lexists(file):
        return b"replace", paths[1]

for file in filter(None, sys.stdin.buffer.read().split(b"\\0")):
    if found := reach(file):
        how, place = found
        sys.stdout.buffer.write(how + b"\\0" + file + b"\\0" + place + b"\\0")
"""


# One kill(-1) reaches everything the user runs at once. Going through a list would miss
# a program that keeps starting itself again. This process takes the user's rights to
# send signals and nothing more, and a real ID of its own, so the user cannot stop it.
_KILL = """
import ctypes, os, sys
user, spare = map(int, sys.argv[1:])
os.setresuid(spare, user, 0)  # is it allowed to?
os.setresuid(spare, 0, 0)
os.write(1, b"1")
os.read(0, 1)
os.setresuid(spare, user, 0)
try:
    os.kill(-1, 9)
except ProcessLookupError:
    pass  # nothing is left, as when the scorer is the first process of a container
# Shared memory, semaphores and messages (System V) belong to no program, so they stay
# until somebody removes them.
libc = ctypes.CDLL(None)
for kind, name, remove in (
    ("shm", "shmid", lambda i: libc.shmctl(i, 0, None)),
    ("sem", "semid", lambda i: libc.semctl(i, 0, 0)),
    ("msg", "msqid", lambda i: libc.msgctl(i, 0, None)),
):
    if os.path.exists(f"/proc/sysvipc/{kind}"):
        names, *rows = map(str.split, open(f"/proc/sysvipc/{kind}"))
        for row in (dict(zip(names, row)) for row in rows):
            if str(user) in (row["uid"], row["cuid"]):
                remove(int(row[name]))
"""

_STUCK = set()  # users with programs that could not be ended
_FREEING = threading.Lock()  # a late try must not end the next policy of that user


def _free_user(user):
    """This user, or another one while programs of an earlier policy cannot be ended."""
    with _FREEING:
        for stuck in tuple(
            _STUCK
        ):  # perhaps they can now, and then they give up their room
            with suppress(OSError, RuntimeError):
                _End(stuck).everything(seconds=1)
        if user in _STUCK:
            return next(i for i in count(user + 1000) if not _programs(i))
    if _programs(user):
        raise RuntimeError(
            f"User {user} already runs programs. Pass another ID as user="
        )
    return user


class _End:
    """Ends all programs of a user. Made before the user has any.

    It waits in a process of its own from the start: a policy that has taken every
    process of the container leaves no room for another one. It also acts when the scorer
    is killed.
    """

    def __init__(self, user):
        self.user = user
        self._become_their_parent()
        self._start()

    def _start(self):
        # Two users that end at the same time need two of these IDs: whoever has one can
        # end every process that has it.
        first = (self.user + 30000) % 60000 + 100
        spare = next(i for i in count(first) if i != self.user and not _programs(i))
        self._process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _KILL, str(self.user), str(spare)],
            cwd="/", bufsize=0, start_new_session=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )  # fmt: skip
        if self._process.stdout.read(1) != b"1":
            self.close()
            raise RuntimeError(
                f"The scorer cannot end the programs of user {self.user}. As root it needs "
                "the rights to change its user and to end programs (CAP_SETUID and CAP_KILL)"
            )

    @staticmethod
    def _become_their_parent():
        """Collect programs that lose their parent, as the first process should.

        In a container that is often the scorer or a shell, which collects nothing. What
        has ended then still counts, until there is no room for the next policy.
        """
        import ctypes

        set_child_subreaper = 36
        ctypes.CDLL(None).prctl(set_child_subreaper, 1, 0, 0, 0)

    def everything(self, policy=None, seconds=10.0):
        """End what the user runs, also what left the policy's process group.

        Raises ``PolicyError`` if something is still there after this time.
        """
        worked = self.close()
        deadline = time.monotonic() + seconds
        while (
            left := not worked or _programs(self.user)
        ) and time.monotonic() < deadline:
            if not worked:  # somebody ended it before it could
                with suppress(OSError, RuntimeError):
                    self._start()
                    worked = self.close()
            time.sleep(0.001)  # they have the signal, and end as soon as they can
        if left:
            _STUCK.add(self.user)
            raise PolicyError("The policy left programs that cannot be ended")
        _STUCK.discard(self.user)
        if policy is not None:
            policy.wait()
        while ended := _programs(self.user, ended=True):
            for process in ended:
                with suppress(ChildProcessError):  # somebody else has collected it
                    os.waitpid(process, 0)

    def close(self) -> bool:
        """Let it do its work, and say whether it did."""
        try:
            self._process.communicate(b"1", timeout=10)
        except (subprocess.TimeoutExpired, ValueError):  # stuck, or closed before
            self._process.kill()
        return self._process.wait() == 0


def _frame(message):
    data = encode({"v": VERSION, **plain(message, arrays=True)}, arrays=True)
    return _SIZE.pack(len(data)) + data


# The policy's side. Everything below runs in the policy's process.


def _give_up_rights():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform != "linux":
        return
    import ctypes

    prctl = ctypes.CDLL(None).prctl
    no_new_privileges = 38  # programs such as sudo cannot give rights back
    if prctl(no_new_privileges, 1, 0, 0, 0) != 0:
        raise OSError("Cannot give up the right to gain privileges")
    parent_death_signal = 1  # a scorer that is killed cannot end its policy
    if prctl(parent_death_signal, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError("Cannot end together with the scorer")


def _limit(kind, most):
    import resource

    _, hard = resource.getrlimit(kind)
    most = most if hard == resource.RLIM_INFINITY else min(most, hard)
    resource.setrlimit(kind, (most, most))


def _fit(policy, given, offers):
    """Add what the policy asks for by name, and say which input is missing."""
    import inspect

    try:
        named = inspect.signature(policy).parameters
    except (TypeError, ValueError):
        return given
    given = {key: offers[key] for key in offers if key in named} | given
    by_name = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    missing = [
        key
        for key, item in named.items()
        if item.kind in by_name and item.default is item.empty and key not in given
    ]
    if missing:
        raise TypeError(
            f"Policy is missing {len(missing)} required input{'s'[: len(missing) - 1]}: "
            f"{', '.join(missing)}. Add --input {missing[0]}=FILE to the command that "
            "runs the policy"
        )
    return given


def _serve(link):
    import numpy  # noqa: F401  fails here if this user cannot open the packages

    link.sendall(_frame({"ready": True}))
    source = link.makefile("rb")

    def receive():
        head = source.read(_SIZE.size)
        if len(head) < _SIZE.size:
            raise SystemExit  # the scorer is done
        return decode(source.read(*_SIZE.unpack(head)), arrays=True)

    try:
        start = receive()
        sys.path.insert(0, os.getcwd())
        from policy import Policy

        given = start["inputs"]
        given |= {key: Path(path) for key, path in start["files"].items()}
        if start["models"]:
            from mujoco import MjModel

            for key, path in start["models"].items():
                given[key] = MjModel.from_binary_path(path)
        policy = Policy(**_fit(Policy, given, start["offers"]))
        link.sendall(_frame({"ready": True}))
        while True:
            link.sendall(_frame({"action": policy(receive()["observation"])}))
    except Exception:
        link.sendall(_frame({"error": traceback.format_exc()[-_TEXT:]}))


def _main():
    import resource

    link = socket.socket(fileno=int(sys.argv[1]))
    link.set_inheritable(False)
    _give_up_rights()
    if sys.argv[2] == "limited":
        _limit(resource.RLIMIT_NPROC, 1024)  # threads count too
        _limit(resource.RLIMIT_FSIZE, 1 << 28)
    _serve(link)


if __name__ == "__main__":
    _main()
