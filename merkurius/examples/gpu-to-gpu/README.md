# GPU to GPU

Two GPUs, on two nodes, play ping-pong: GPU A sends an array of numbers, GPU B
adds them up and sends back the sum, three times.

`gpu_to_gpu.m` is the whole demo. GPU A and GPU B are GPU processes, `gpu_a`
and `gpu_b`: each runs on its node's GPU for as long as the demo does, and
sends and receives on its own. Node A's `main` spawns GPU A on its GPU and
GPU B on node B's, gives GPU A GPU B's mailbox, and checks the sums GPU A
reports. Node B runs no code of its own.

The lines marked `[GPU A]` and `[GPU B]` are printed from the GPUs, through
their hosts; those marked `[node A]` are printed by node A's `main`.

## Running it

From `examples/`, with `merkc` built:

    make run-gpu-to-gpu

That compiles the demo and starts it with `utils/merkrun` as a job of two
nodes on this machine: two operating system processes, each with a GPU of
its own, from those `ROCR_VISIBLE_DEVICES` names if it is set. `CU_MASK=0-15`
puts both on one GPU instead, each with half of those compute units; on a
gfx90a, two nodes' GPU processes on one GPU may then not run at once
(`docs/EXPERIMENTS.md`, M2). `ARCH=` sets the GPUs' architectures, every one
that `amdgpu-arch` finds by default, and `PORT=` the port the nodes meet
on. For a machine without a GPU,
`make run-gpu-to-gpu-cpu` runs the GPU processes on the CPU.

At the end, each node prints its sends' routes:

    routes: 0 in a kernel, 0 between GPUs, 1 between nodes, 1 through the hosts

On one machine the two GPUs send to each other directly, through GPU memory
the nodes share (`MERK_GPU_PEER=1`), if they are joined by a GPU fabric, as
xGMI joins the GPUs of an MI250, or are one GPU: no host is on the way of an
array or a sum. GPUs joined only by PCIe send through the hosts. `PEER=0` sends them through the hosts and over TCP instead, the route
between any two nodes. GPU A's reports to `main`, a mailbox of the host's,
go through its host either way. `gpu_to_gpu.m` describes both routes.

On two machines, build it with `make gpu-to-gpu`, put it at the same path
on both, and start it with merkrun's `--hosts`, which reaches the second
machine by ssh:

    OMP_TARGET_OFFLOAD=MANDATORY python3 ../utils/merkrun -n 2 \
        --hosts localhost,OTHER_HOST build/gpu_to_gpu

Between machines the sends go through the hosts.
