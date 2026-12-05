"""Runs pingpong's node 2 and node 1 against each other over loopback.

Usage: pair.py PROGRAM WHERE ROUNDS [PARTNER]

WHERE is cpu or gpu, node 1's side. PARTNER is node 2's, partner by default
or partner-gpu, which answers from a target region. Node 2 prints its port
first, which node 1 is given. Both run with a cookie in MERK_COOKIE and
HOME a temporary directory, so that neither reads or makes the user's
~/.merkurius.cookie. Node 1's output is printed.

WHERE may also be host-processes or gpu-processes: a process on each node,
at the host or on the GPU, and PARTNER is then host or gpu, node 2's place,
WHERE's by default. When both nodes' processes are on one GPU, each gets
half of the compute units that LIBOMPTARGET_AMDGPU_CU_MASK gives, whole work
group processors, so that their persistent kernels never wait for each
other's; without a mask that is refused, as each would take every unit.
"""

import os
import shutil
import subprocess
import sys
import tempfile

PROGRAM, WHERE, ROUNDS = sys.argv[1:4]
PROCESSES = WHERE.endswith("-processes")
PLACE = WHERE[: -len("-processes")] if PROCESSES else None
PARTNER = sys.argv[4] if len(sys.argv) > 4 else (PLACE or "partner")
HOME = tempfile.mkdtemp()
ENVIRONMENT = dict(os.environ, MERK_COOKIE="pingpong", HOME=HOME)
LIMIT = 600


def split_mask(mask):
    """Two halves of a CU mask "first-last", each of whole WGPs."""
    first, last = (int(n) for n in mask.split("-"))
    half = first + (last - first + 1) // 4 * 2
    return f"{first}-{half - 1}", f"{half}-{last}"


node1_environment = node2_environment = ENVIRONMENT
if PROCESSES:
    partner_arguments = ["partner-processes", PARTNER]
    node1_arguments = ["processes", PLACE]
    if PLACE == "gpu" and PARTNER == "gpu":
        mask = os.environ.get("LIBOMPTARGET_AMDGPU_CU_MASK")
        if not mask:
            sys.exit("both nodes on the GPU need LIBOMPTARGET_AMDGPU_CU_MASK")
        low, high = split_mask(mask)
        node1_environment = dict(ENVIRONMENT, LIBOMPTARGET_AMDGPU_CU_MASK=low)
        node2_environment = dict(ENVIRONMENT, LIBOMPTARGET_AMDGPU_CU_MASK=high)
else:
    partner_arguments = [PARTNER]
    node1_arguments = [WHERE]

try:
    partner = subprocess.Popen([PROGRAM, *partner_arguments],
                               stdout=subprocess.PIPE, text=True,
                               env=node2_environment)
    line = partner.stdout.readline()
    if not line.startswith("listening "):
        partner.kill()
        sys.exit(f"the partner did not listen: {line!r}")
    node1 = subprocess.run(
        [PROGRAM, *node1_arguments, line.split()[1], ROUNDS],
        env=node1_environment, timeout=LIMIT)
    partner.wait(timeout=LIMIT)
    sys.exit(node1.returncode or partner.returncode)
finally:
    shutil.rmtree(HOME)
