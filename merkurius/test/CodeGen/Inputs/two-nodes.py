"""Runs a program's nodes against each other over loopback.

Usage: two-nodes.py PROGRAM [SCENARIO...]

With no scenarios, it runs process-remote.m's: pingpong, stall,
simultaneous and cookie. first-slice is omp-target-two-nodes.m's.

Each node is the program with a role as its argument. A node that listens
prints "listening PORT" first, and the driver passes the port to the
other. Every node runs with a tick time of one second, a cookie in
MERK_COOKIE, and HOME a temporary directory, so that no node reads or makes
the user's ~/.merkurius.cookie.

- pingpong: a server, and a client that connects to it, looks names up,
  sends to it and gets replies, idles for three seconds, and sees the
  server close a mailbox and quit.
- stall: a client connects, the driver stops the server with SIGSTOP, and
  the client's lookup must fail as the connection is lost, within a few
  tick times.
- simultaneous: two peers connect to each other at once, exchange
  messages both ways, and must each end with one connection; repeated, as
  which connection wins is a race.
- cookie: a node with another cookie is refused, and one with the same is
  not; without MERK_COOKIE, ~/.merkurius.cookie is made, readable by its
  owner only, and used; a file that others can read, an empty one, an
  empty MERK_COOKIE and no HOME stop a node from listening.
- first-slice: a partner node listens, and a region node connects to it
  and exchanges with it from a target region, which may run on a GPU.
- both-regions: first-slice with the partner answering from a target
  region too, so two GPUs, or one used by two processes, exchange messages.
- monitors: process-remote-monitor.m's server, and a client that watches
  and stops its processes, and sees it quit.
- fence: that server, and a client that watches its process; the driver
  stops the server with SIGSTOP until the client has seen the loss, and
  then lets it run, and the client tries to connect to it again.
- in-flight: that server, and a client that a process of it streams
  numbers to; the driver kills the server with SIGKILL meanwhile.
- three: two such servers, b and c, and a client connected to both; the
  driver kills b with SIGKILL.
- partition: that server, and a client whose fault injector silences its
  connection to the server; the schedule is shown without its times.
- processes: process-gpu-two-nodes.m's echo node, and a ping node that
  connects to it, with their processes at the host.
- gpu-processes: the same with their processes at each node's GPU. When
  both nodes use one GPU, each gets half of the compute units that
  LIBOMPTARGET_AMDGPU_CU_MASK gives, so that their persistent kernels never
  wait for each other's to leave room: 0-19 and 20-39 of 0-39. Without
  a mask it is refused, as both would take every unit of one GPU.

The output is each node's, prefixed with its role, apart from the ports.
"""

import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time

PROGRAM = sys.argv[1]
HOME = tempfile.mkdtemp()
ENVIRONMENT = dict(os.environ, MERK_TICK_TIME="1", MERK_COOKIE="the cookie",
                   HOME=HOME)
LIMIT = 120
ROUNDS = 20
PEER = ["connected", "100 pongs in order", "connections: 1", "bye"]


def start(*arguments, environment=None):
    node = subprocess.Popen(
        [PROGRAM, *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment or ENVIRONMENT,
    )
    watchdog = threading.Timer(LIMIT, node.kill)
    watchdog.daemon = True
    watchdog.start()
    return node


def port_of(node, role):
    line = node.stdout.readline()
    if not line.startswith("listening "):
        node.kill()
        _, error = node.communicate()
        print(f"{role} did not listen: {line!r} {error!r}")
        sys.exit(1)
    return line.split()[1]


def finish(node, role):
    output, error = node.communicate(timeout=LIMIT)
    if node.returncode != 0 or error:
        print(f"{role} exited with {node.returncode}: {error!r}")
    return output.splitlines()


def pingpong():
    print("pingpong:")
    server = start("server")
    port = port_of(server, "server")
    client = start("client", port)
    for line in finish(client, "client"):
        print("client: " + line)
    print("server: listening")
    for line in finish(server, "server"):
        print("server: " + line)


def stall():
    print("stall:")
    server = start("server")
    port = port_of(server, "server")
    client = start("stall", port)
    print("client: " + client.stdout.readline().rstrip("\n"))
    server.send_signal(signal.SIGSTOP)
    # kill returns before all of the server's threads have stopped: the one
    # that takes the signal stops the others once it runs, and until then
    # they can still answer.
    os.waitpid(server.pid, os.WUNTRACED)
    began = time.monotonic()
    client.stdin.write("go\n")
    client.stdin.flush()
    lines = finish(client, "client")
    took = time.monotonic() - began
    server.send_signal(signal.SIGCONT)
    server.kill()
    server.communicate()
    for line in lines:
        print("client: " + line)
    within = "yes" if 0.5 <= took <= 10 else f"no, {took:.2f} seconds"
    print("lost within 0.5 to 10 seconds: " + within)


def simultaneous():
    print("simultaneous:")
    for round in range(ROUNDS):
        a = start("peer")
        b = start("peer")
        port_a = port_of(a, "a")
        port_b = port_of(b, "b")
        a.stdin.write(port_b + "\n")
        b.stdin.write(port_a + "\n")
        a.stdin.flush()
        b.stdin.flush()
        lines_a = finish(a, "a")
        lines_b = finish(b, "b")
        if lines_a != PEER or lines_b != PEER:
            print(f"round {round}: a {lines_a} b {lines_b}")
            return
    print(f"{ROUNDS} rounds as expected")


def run(role, *arguments, **changes):
    """A node's output on one line, with HOME's path written as HOME."""
    environment = dict(ENVIRONMENT)
    for name, value in changes.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    lines = finish(start(role, *arguments, environment=environment), role)
    return " ".join(lines).replace(HOME, "HOME")


def stop(node):
    node.kill()
    node.communicate()


def cookie():
    print("cookie:")
    server = start("server")
    port = port_of(server, "server")
    print("another cookie: " + run("probe", port, MERK_COOKIE="another"))
    print("the same cookie: " + run("probe", port))
    stop(server)
    # The file, made by the first node that needs it.
    path = os.path.join(HOME, ".merkurius.cookie")
    print("no file, listen: " + run("listen", MERK_COOKIE=None))
    mode = stat.S_IMODE(os.stat(path).st_mode)
    with open(path) as file:
        made = file.read()
    print("made: mode %o, 20 capital letters: %s" %
          (mode, "yes" if re.fullmatch("[A-Z]{20}", made) else repr(made)))
    environment = dict(ENVIRONMENT)
    del environment["MERK_COOKIE"]
    server = start("server", environment=environment)
    port = port_of(server, "server")
    print("the file's cookie: " + run("probe", port, MERK_COOKIE=None))
    print("it in MERK_COOKIE: " + run("probe", port, MERK_COOKIE=made))
    stop(server)
    # Its first line, without the spaces after it.
    os.chmod(path, 0o600)
    with open(path, "w") as file:
        file.write("first line \t\nsecond line\n")
    server = start("server", environment=environment)
    port = port_of(server, "server")
    print("first line: " + run("probe", port, MERK_COOKIE="first line"))
    print("both lines: " +
          run("probe", port, MERK_COOKIE="first line\nsecond line"))
    stop(server)
    os.chmod(path, 0o640)
    print("readable by its group: " + run("listen", MERK_COOKIE=None))
    os.chmod(path, 0o600)
    with open(path, "w") as file:
        file.write("\n")
    print("empty: " + run("listen", MERK_COOKIE=None))
    print("empty MERK_COOKIE: " + run("listen", MERK_COOKIE=""))
    print("no HOME: " + run("listen", MERK_COOKIE=None, HOME=None))


def first_slice():
    print("first-slice:")
    partner = start("partner")
    port = port_of(partner, "partner")
    region = start("region", port)
    for line in finish(region, "region"):
        print("region: " + line)
    print("partner: listening")
    for line in finish(partner, "partner"):
        print("partner: " + line)


def both_regions():
    print("both-regions:")
    partner = start("partner-region")
    port = port_of(partner, "partner-region")
    region = start("region", port)
    for line in finish(region, "region"):
        print("region: " + line)
    print("partner: listening")
    for line in finish(partner, "partner-region"):
        print("partner: " + line)


def two_node_processes(where, echo_changes, ping_changes):
    print("gpu-processes:" if where == "gpu" else "processes:")
    echo = start("echo", where, environment=dict(ENVIRONMENT, **echo_changes))
    port = port_of(echo, "echo")
    ping = start("ping", where, port,
                 environment=dict(ENVIRONMENT, **ping_changes))
    for line in finish(ping, "ping"):
        print("ping: " + line)
    print("echo: listening")
    for line in finish(echo, "echo"):
        print("echo: " + line)


def processes():
    two_node_processes("host", {}, {})


def split_mask(mask):
    """Two halves of a CU mask "first-last", each of whole WGPs."""
    first, last = (int(n) for n in mask.split("-"))
    half = first + (last - first + 1) // 4 * 2
    return f"{first}-{half - 1}", f"{half}-{last}"


def gpu_processes():
    # Without a mask both nodes' kernels would take every compute unit of
    # the same GPU. Temporary: until two GPUs of a server are given one to
    # each node, which needs the visible GPUs' handling, that is refused.
    mask = os.environ.get("LIBOMPTARGET_AMDGPU_CU_MASK")
    if not mask:
        print("gpu-processes needs LIBOMPTARGET_AMDGPU_CU_MASK")
        sys.exit(1)
    low, high = split_mask(mask)
    two_node_processes("gpu", {"LIBOMPTARGET_AMDGPU_CU_MASK": high},
                       {"LIBOMPTARGET_AMDGPU_CU_MASK": low})


def monitors():
    print("monitors:")
    server = start("server")
    port = port_of(server, "server")
    client = start("client", port)
    for line in finish(client, "client"):
        print("client: " + line)
    print("server: listening")
    for line in finish(server, "server"):
        print("server: " + line)


def fence():
    print("fence:")
    server = start("server")
    port = port_of(server, "server")
    client = start("fenced", port)
    print("client: " + client.stdout.readline().rstrip("\n"))
    server.send_signal(signal.SIGSTOP)
    os.waitpid(server.pid, os.WUNTRACED)
    client.stdin.write("go\n")
    client.stdin.flush()
    print("client: " + client.stdout.readline().rstrip("\n"))
    server.send_signal(signal.SIGCONT)
    client.stdin.write("go\n")
    client.stdin.flush()
    lines = finish(client, "client")
    server.stdin.write("done\n")
    server.stdin.flush()
    for line in lines:
        print("client: " + line)
    print("server: listening")
    for line in finish(server, "server"):
        print("server: " + line)


def in_flight():
    print("in-flight:")
    server = start("server")
    port = port_of(server, "server")
    client = start("in-flight", port)
    print("client: " + client.stdout.readline().rstrip("\n"))
    server.kill()
    server.communicate()
    for line in finish(client, "client"):
        print("client: " + line)
    print("server: killed" if server.returncode == -signal.SIGKILL else
          f"server: exited with {server.returncode}")


def three():
    print("three:")
    b = start("server")
    port_b = port_of(b, "b")
    c = start("server")
    port_c = port_of(c, "c")
    client = start("three", port_b, port_c)
    print("client: " + client.stdout.readline().rstrip("\n"))
    b.kill()
    b.communicate()
    client.stdin.write("go\n")
    client.stdin.flush()
    for line in finish(client, "client"):
        print("client: " + line)
    print("b: killed" if b.returncode == -signal.SIGKILL else
          f"b: exited with {b.returncode}")
    print("c: listening")
    for line in finish(c, "c"):
        print("c: " + line)


def partition():
    print("partition:")
    server = start("server")
    port = port_of(server, "server")
    path = os.path.join(HOME, "partition.schedule")
    # The seed's first fault comes at 836 ms, once the client is set up.
    environment = dict(ENVIRONMENT, MERK_FAULTS=(
        "seed=1 mtbf=1000 partition count=1 log=" + path))
    client = start("partitioned", port, environment=environment)
    for line in finish(client, "client"):
        print("client: " + line)
    stop(server)
    with open(path) as file:
        for line in file:
            print("schedule: " + re.sub(r"^[0-9]+ ", "MS ", line.rstrip("\n")))


SCENARIOS = {
    "pingpong": pingpong,
    "stall": stall,
    "simultaneous": simultaneous,
    "cookie": cookie,
    "first-slice": first_slice,
    "both-regions": both_regions,
    "monitors": monitors,
    "fence": fence,
    "in-flight": in_flight,
    "three": three,
    "partition": partition,
    "processes": processes,
    "gpu-processes": gpu_processes,
}

try:
    for name in sys.argv[2:] or ["pingpong", "stall", "simultaneous", "cookie"]:
        SCENARIOS[name]()
finally:
    shutil.rmtree(HOME)
