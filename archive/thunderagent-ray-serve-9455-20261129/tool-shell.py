"""Run a benchmark shell command without sockets."""

import ctypes as c
import errno
import os
import sys

lib = c.CDLL("libseccomp.so.2")
lib.seccomp_init.argtypes = [c.c_uint32]
lib.seccomp_init.restype = c.c_void_p
lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
lib.seccomp_load.argtypes = [c.c_void_p]
ctx = lib.seccomp_init(0x7FFF0000)
if not ctx:
    raise RuntimeError("seccomp initialization failed")
for name in (
    b"socket",
    b"socketpair",
    b"io_uring_setup",
    b"ptrace",
    b"process_vm_writev",
    b"pidfd_getfd",
):
    nr = lib.seccomp_syscall_resolve_name(name)
    if nr >= 0 and lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
        raise RuntimeError(name)
if lib.seccomp_load(ctx):
    raise RuntimeError("seccomp load failed")
os.execv("/bin/bash", ["bash", "-c", sys.argv[1]])
