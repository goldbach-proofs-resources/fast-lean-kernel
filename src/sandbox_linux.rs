//! Linux PureKernel containment for `--serve-kproof --sandbox-dir <DIR>`.
//!
//! Enforces defense-in-depth after base `.olean` preloading and before entering `serve_stdio`:
//! 1. `RLIMIT_CORE = 0` (disable core dumps).
//! 2. `PR_SET_NO_NEW_PRIVS = 1`.
//! 3. Landlock LSM read-only directory confinement to the canonical `--sandbox-dir`.
//! 4. seccomp-BPF syscall filter denying process execution, `fork`/`vfork`, networking,
//!    filesystem/metadata mutation (`pwrite64`, `unlink*`, `rename*`, `chmod*`, `chown*`,
//!    `mkdir*`, `rmdir`, `symlink*`, `link*`, `truncate*`, writable `open`/`openat`), and
//!    non-thread `clone`, while permitting read-only file opens, `mmap`/`mprotect`/`brk`/
//!    `madvise`, `futex`/`clone(CLONE_THREAD)` for multi-threaded `std::thread::scope` checking,
//!    stdio/pipe `read`/`write`, `fstat`/`newfstatat`/`statx`/`close`, `clock_gettime`/
//!    `getrandom`, and `exit`/`exit_group`/`rt_sigreturn`.

/// A validated, inode-pinned `--sandbox-dir` opened before `.olean` preloading so swapping the
/// directory path for a symlink during preload cannot redirect Landlock confinement.
pub struct PinnedSandboxDir {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    dir_file: std::fs::File,
}

/// Validate, canonicalize, and inode-pin `--sandbox-dir` before `.olean` preloading.
///
/// Preserves valid leading/trailing whitespace in existing directory names while rejecting
/// empty, whitespace-only, NUL-containing, missing, or non-directory paths.
pub fn pin_sandbox_dir(raw: &str) -> Result<PinnedSandboxDir, String> {
    if raw.is_empty() || raw.trim().is_empty() || raw.as_bytes().contains(&0) {
        return Err("--sandbox-dir requires a non-empty directory path".to_string());
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("--sandbox-dir is only supported on Linux".to_string())
    }
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "x86_64", target_arch = "aarch64"))
    ))]
    {
        Err("--sandbox-dir is only supported on Linux x86_64 and aarch64".to_string())
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let dir_file = linux_impl::pin_sandbox_dir_inner(raw)?;
        Ok(PinnedSandboxDir { dir_file })
    }
}

#[cfg(not(target_os = "linux"))]
pub fn apply_sandbox(_sandbox_dir: PinnedSandboxDir) -> Result<(), String> {
    Err("--sandbox-dir is only supported on Linux".to_string())
}

#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
pub fn apply_sandbox(_sandbox_dir: PinnedSandboxDir) -> Result<(), String> {
    Err("--sandbox-dir is only supported on Linux x86_64 and aarch64".to_string())
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn apply_sandbox(sandbox_dir: PinnedSandboxDir) -> Result<(), String> {
    linux_impl::apply_sandbox_inner(sandbox_dir.dir_file)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_impl {
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Path;

    // Linux UAPI constants (<linux/prctl.h>, <linux/seccomp.h>, <linux/landlock.h>, <linux/filter.h>)
    const PR_SET_SECCOMP: usize = 22;
    const PR_SET_NO_NEW_PRIVS: usize = 38;
    const SECCOMP_MODE_FILTER: usize = 2;

    const RLIMIT_CORE: usize = 4;

    const O_PATH: i32 = 0o10000000;
    const OPEN_WRITE_MASK: u32 = 0o3 | 0o100 | 0o1000 | 0o2000; // WRONLY|RDWR|ACCMODE|CREAT|TRUNC|APPEND
    const CLONE_THREAD: u32 = 0x0001_0000;

    const LANDLOCK_CREATE_RULESET_VERSION: usize = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: usize = 1;
    const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
    const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
    const LANDLOCK_ACCESS_FS_ABI1_MASK: u64 = (1 << 13) - 1;
    const LANDLOCK_ACCESS_FS_REFER: u64 = 1 << 13;
    const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;
    const LANDLOCK_ACCESS_NET_BIND_TCP: u64 = 1 << 0;
    const LANDLOCK_ACCESS_NET_CONNECT_TCP: u64 = 1 << 1;

    const SYS_LANDLOCK_CREATE_RULESET: usize = 444;
    const SYS_LANDLOCK_ADD_RULE: usize = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: usize = 446;

    const EPERM: u32 = 1;
    const ENOTDIR: i32 = 20;
    const ENOSYS: u32 = 38;
    const MAX_KERNEL_ERRNO: isize = 4095;

    // Classic BPF instructions
    const BPF_LD_W_ABS: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
    const BPF_JMP_JA: u16 = 0x05; // BPF_JMP | BPF_JA | BPF_K
    const BPF_JMP_JEQ_K: u16 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
    const BPF_JMP_JSET_K: u16 = 0x45; // BPF_JMP | BPF_JSET | BPF_K
    const BPF_RET_K: u16 = 0x06; // BPF_RET | BPF_K

    const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
    const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
    const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

    const SECCOMP_DATA_NR_OFFSET: u32 = 0;
    const SECCOMP_DATA_ARCH_OFFSET: u32 = 4;
    const SECCOMP_DATA_ARG0_LO_OFFSET: u32 = 16;
    #[cfg(target_arch = "x86_64")]
    const SECCOMP_DATA_ARG1_LO_OFFSET: u32 = 24;
    const SECCOMP_DATA_ARG2_LO_OFFSET: u32 = 32;

    #[cfg(target_arch = "x86_64")]
    mod arch {
        pub const AUDIT_ARCH: u32 = 0xC000_003E; // EM_X86_64 (62) | 64BIT | LE
        pub const O_DIRECTORY: i32 = 0o0200000;
        pub const O_NOFOLLOW: i32 = 0o0400000;
        pub const SYS_CLOSE: usize = 3;
        pub const SYS_PRCTL: usize = 157;
        pub const SYS_SETRLIMIT: usize = 160;
        pub const SYS_PRLIMIT64: usize = 302;

        pub const SYS_OPEN: Option<u32> = Some(2);
        pub const SYS_OPENAT: u32 = 257;
        pub const SYS_CLONE: u32 = 56;
        pub const SYS_CLONE3: u32 = 435;

        pub const ALLOWED_SYSCALLS: &[u32] = &[
            0,   // read
            1,   // write
            3,   // close
            4,   // stat
            5,   // fstat
            6,   // lstat
            8,   // lseek
            9,   // mmap
            10,  // mprotect
            11,  // munmap
            12,  // brk
            13,  // rt_sigaction
            14,  // rt_sigprocmask
            15,  // rt_sigreturn
            17,  // pread64
            19,  // readv
            20,  // writev
            21,  // access
            24,  // sched_yield
            25,  // mremap
            28,  // madvise
            32,  // dup
            33,  // dup2
            35,  // nanosleep
            39,  // getpid
            60,  // exit
            72,  // fcntl
            79,  // getcwd
            89,  // readlink
            96,  // gettimeofday
            102, // getuid
            104, // getgid
            107, // geteuid
            108, // getegid
            110, // getppid
            131, // sigaltstack
            186, // gettid
            202, // futex
            204, // sched_getaffinity
            217, // getdents64
            218, // set_tid_address
            219, // restart_syscall
            228, // clock_gettime
            229, // clock_getres
            230, // clock_nanosleep
            231, // exit_group
            234, // tgkill
            262, // newfstatat
            267, // readlinkat
            269, // faccessat
            273, // set_robust_list
            274, // get_robust_list
            292, // dup3
            302, // prlimit64
            318, // getrandom
            332, // statx
            334, // rseq
            436, // close_range
            439, // faccessat2
            449, // futex_waitv
        ];
    }

    #[cfg(target_arch = "aarch64")]
    mod arch {
        pub const AUDIT_ARCH: u32 = 0xC000_00B7; // EM_AARCH64 (183) | 64BIT | LE
        pub const O_DIRECTORY: i32 = 0o0040000;
        pub const O_NOFOLLOW: i32 = 0o0100000;
        pub const SYS_CLOSE: usize = 57;
        pub const SYS_PRCTL: usize = 167;
        pub const SYS_SETRLIMIT: usize = 164;
        pub const SYS_PRLIMIT64: usize = 261;

        pub const SYS_OPEN: Option<u32> = None;
        pub const SYS_OPENAT: u32 = 56;
        pub const SYS_CLONE: u32 = 220;
        pub const SYS_CLONE3: u32 = 435;

        pub const ALLOWED_SYSCALLS: &[u32] = &[
            17,  // getcwd
            23,  // dup
            24,  // dup3
            25,  // fcntl
            48,  // faccessat
            57,  // close
            61,  // getdents64
            62,  // lseek
            63,  // read
            64,  // write
            65,  // readv
            66,  // writev
            67,  // pread64
            78,  // readlinkat
            79,  // newfstatat
            80,  // fstat
            93,  // exit
            94,  // exit_group
            96,  // set_tid_address
            98,  // futex
            99,  // set_robust_list
            100, // get_robust_list
            101, // nanosleep
            113, // clock_gettime
            114, // clock_getres
            115, // clock_nanosleep
            123, // sched_getaffinity
            124, // sched_yield
            128, // restart_syscall
            131, // tgkill
            132, // sigaltstack
            134, // rt_sigaction
            135, // rt_sigprocmask
            139, // rt_sigreturn
            169, // gettimeofday
            172, // getpid
            173, // getppid
            174, // getuid
            175, // geteuid
            176, // getgid
            177, // getegid
            178, // gettid
            214, // brk
            215, // munmap
            216, // mremap
            222, // mmap
            226, // mprotect
            233, // madvise
            261, // prlimit64
            278, // getrandom
            291, // statx
            293, // rseq
            436, // close_range
            439, // faccessat2
            449, // futex_waitv
        ];
    }

    #[repr(C)]
    struct RLimit64 {
        rlim_cur: u64,
        rlim_max: u64,
    }

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockFilter {
        code: u16,
        jt: u8,
        jf: u8,
        k: u32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    struct FdGuard(usize);

    impl Drop for FdGuard {
        fn drop(&mut self) {
            let _ = syscall(arch::SYS_CLOSE, [self.0, 0, 0, 0, 0, 0]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    // SAFETY: Caller supplies a valid Linux x86_64 syscall number and register-sized arguments;
    // kernel errors (-4095..=-1) are converted to `io::Error` by `syscall()`.
    unsafe fn raw_syscall6(
        nr: usize,
        a1: usize,
        a2: usize,
        a3: usize,
        a4: usize,
        a5: usize,
        a6: usize,
    ) -> isize {
        let ret: isize;
        core::arch::asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a1,
            in("rsi") a2,
            in("rdx") a3,
            in("r10") a4,
            in("r8") a5,
            in("r9") a6,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
        ret
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    // SAFETY: Caller supplies a valid Linux aarch64 syscall number and register-sized arguments;
    // kernel errors (-4095..=-1) are converted to `io::Error` by `syscall()`.
    unsafe fn raw_syscall6(
        nr: usize,
        a1: usize,
        a2: usize,
        a3: usize,
        a4: usize,
        a5: usize,
        a6: usize,
    ) -> isize {
        let ret: isize;
        core::arch::asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a1 => ret,
            in("x1") a2,
            in("x2") a3,
            in("x3") a4,
            in("x4") a5,
            in("x5") a6,
            options(nostack),
        );
        ret
    }

    fn syscall(nr: usize, args: [usize; 6]) -> io::Result<usize> {
        // SAFETY: `raw_syscall6` executes an OS syscall; all callers in this module pass
        // stack-pinned `#[repr(C)]` structs or scalar descriptors valid for the call duration.
        #[allow(unsafe_code)]
        let ret = unsafe {
            raw_syscall6(nr, args[0], args[1], args[2], args[3], args[4], args[5])
        };
        if (-MAX_KERNEL_ERRNO..0).contains(&ret) {
            Err(io::Error::from_raw_os_error((-ret) as i32))
        } else {
            Ok(ret as usize)
        }
    }

    fn set_core_dump_limit_zero() -> Result<(), String> {
        let lim = RLimit64 {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let lim_ptr = (&lim as *const RLimit64) as usize;
        match syscall(arch::SYS_PRLIMIT64, [0, RLIMIT_CORE, lim_ptr, 0, 0, 0]) {
            Ok(_) => Ok(()),
            Err(e) if e.raw_os_error() == Some(ENOSYS as i32) => {
                syscall(arch::SYS_SETRLIMIT, [RLIMIT_CORE, lim_ptr, 0, 0, 0, 0])
                    .map(|_| ())
                    .map_err(|err| format!("failed to set RLIMIT_CORE=0: {err}"))
            }
            Err(e) => Err(format!("failed to set RLIMIT_CORE=0: {e}")),
        }
    }

    fn set_no_new_privs() -> Result<(), String> {
        syscall(arch::SYS_PRCTL, [PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0, 0])
            .map(|_| ())
            .map_err(|e| format!("failed to enable PR_SET_NO_NEW_PRIVS: {e}"))
    }

    pub(super) fn pin_sandbox_dir_inner(raw: &str) -> Result<File, String> {
        let canon = std::fs::canonicalize(Path::new(raw))
            .map_err(|e| format!("invalid --sandbox-dir {raw:?}: {e}"))?;
        let dir_file = OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH | arch::O_NOFOLLOW | arch::O_DIRECTORY)
            .open(&canon)
            .map_err(|e| {
                if e.raw_os_error() == Some(ENOTDIR) {
                    format!("--sandbox-dir is not a directory: {raw:?}")
                } else {
                    format!("invalid --sandbox-dir {raw:?}: {e}")
                }
            })?;
        let meta = dir_file
            .metadata()
            .map_err(|e| format!("invalid --sandbox-dir {raw:?}: {e}"))?;
        if !meta.is_dir() {
            return Err(format!("--sandbox-dir is not a directory: {raw:?}"));
        }
        Ok(dir_file)
    }

    fn apply_landlock(dir_file: File) -> Result<(), String> {
        let abi = syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            [0, 0, LANDLOCK_CREATE_RULESET_VERSION, 0, 0, 0],
        )
        .map_err(|e| {
            format!(
                "Landlock is unavailable on this kernel ({e}); cannot enforce --sandbox-dir"
            )
        })?;

        let mut handled_fs = LANDLOCK_ACCESS_FS_ABI1_MASK;
        if abi >= 2 {
            handled_fs |= LANDLOCK_ACCESS_FS_REFER;
        }
        if abi >= 3 {
            handled_fs |= LANDLOCK_ACCESS_FS_TRUNCATE;
        }
        let handled_net = if abi >= 4 {
            LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP
        } else {
            0
        };
        let attr_size = if abi >= 4 {
            std::mem::size_of::<LandlockRulesetAttr>()
        } else {
            std::mem::size_of::<u64>()
        };
        let attr = LandlockRulesetAttr {
            handled_access_fs: handled_fs,
            handled_access_net: handled_net,
        };
        let ruleset_fd = syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            [(&attr as *const LandlockRulesetAttr) as usize, attr_size, 0, 0, 0, 0],
        )
        .map_err(|e| format!("landlock_create_ruleset failed: {e}"))?;
        let ruleset_guard = FdGuard(ruleset_fd);

        let path_beneath = LandlockPathBeneathAttr {
            allowed_access: LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR,
            parent_fd: dir_file.as_raw_fd(),
        };
        syscall(
            SYS_LANDLOCK_ADD_RULE,
            [
                ruleset_guard.0,
                LANDLOCK_RULE_PATH_BENEATH,
                (&path_beneath as *const LandlockPathBeneathAttr) as usize,
                0,
                0,
                0,
            ],
        )
        .map_err(|e| format!("landlock_add_rule failed: {e}"))?;
        drop(dir_file);

        syscall(SYS_LANDLOCK_RESTRICT_SELF, [ruleset_guard.0, 0, 0, 0, 0, 0])
            .map_err(|e| format!("landlock_restrict_self failed: {e}"))?;
        drop(ruleset_guard);
        Ok(())
    }

    const fn bpf_stmt(code: u16, k: u32) -> SockFilter {
        SockFilter {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }

    const fn bpf_jump(code: u16, k: u32, jt: u8, jf: u8) -> SockFilter {
        SockFilter { code, jt, jf, k }
    }

    fn rel_jump(from_idx: usize, target_idx: usize) -> Result<u8, String> {
        let dist = target_idx
            .checked_sub(from_idx + 1)
            .ok_or_else(|| "invalid backward BPF jump".to_string())?;
        u8::try_from(dist).map_err(|_| format!("BPF jump offset overflow: {dist}"))
    }

    fn build_seccomp_program() -> Result<Vec<SockFilter>, String> {
        // Layout:
        // [0..2]: validate AUDIT_ARCH, else KILL_PROCESS
        // [3]: load syscall nr
        // [4..7]: jump placeholders for clone3, clone, openat, (optional open)
        // [..]: allowlist JEQ jumps to RET_ALLOW
        // [..]: default jump/fallthrough to RET_EPERM
        // check_clone / check_openat / (check_open) -> tail RET_ALLOW / RET_ENOSYS / RET_EPERM
        let mut insns = Vec::with_capacity(96);

        // 0..3: verify architecture
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARCH_OFFSET)); // 0
        insns.push(bpf_jump(BPF_JMP_JEQ_K, arch::AUDIT_ARCH, 1, 0)); // 1
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_KILL_PROCESS)); // 2
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_NR_OFFSET)); // 3

        let clone3_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder clone3 -> RET_ENOSYS
        let clone_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder clone -> check_clone
        let openat_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder openat -> check_openat
        let open_idx = arch::SYS_OPEN.map(|_| {
            let idx = insns.len();
            insns.push(bpf_stmt(BPF_JMP_JA, 0));
            idx
        });

        let mut allow_patch_indices = Vec::with_capacity(arch::ALLOWED_SYSCALLS.len());
        for &nr in arch::ALLOWED_SYSCALLS {
            allow_patch_indices.push(insns.len());
            insns.push(bpf_jump(BPF_JMP_JEQ_K, nr, 0, 0));
        }

        // Default deny for unlisted/blocked syscalls (`execve`, `fork`, `socket`, `unlink`, etc.).
        let default_deny_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0));

        // Conditional handlers
        let check_clone_idx = insns.len();
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG0_LO_OFFSET));
        let clone_jset_idx = insns.len();
        insns.push(bpf_jump(BPF_JMP_JSET_K, CLONE_THREAD, 0, 0));

        let check_openat_idx = insns.len();
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG2_LO_OFFSET));
        let openat_jset_idx = insns.len();
        insns.push(bpf_jump(BPF_JMP_JSET_K, OPEN_WRITE_MASK, 0, 0));

        #[cfg(target_arch = "x86_64")]
        let check_open_pair = {
            let start = insns.len();
            insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG1_LO_OFFSET));
            let jset = insns.len();
            insns.push(bpf_jump(BPF_JMP_JSET_K, OPEN_WRITE_MASK, 0, 0));
            Some((start, jset))
        };
        #[cfg(not(target_arch = "x86_64"))]
        let check_open_pair: Option<(usize, usize)> = None;

        // Shared return tails
        let ret_allow_idx = insns.len();
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_ALLOW));
        let ret_enosys_idx = insns.len();
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_ERRNO | ENOSYS));
        let ret_eperm_idx = insns.len();
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_ERRNO | EPERM));

        // Patch conditional dispatch
        insns[clone3_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_CLONE3,
            rel_jump(clone3_idx, ret_enosys_idx)?,
            0,
        );
        insns[clone_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_CLONE,
            rel_jump(clone_idx, check_clone_idx)?,
            0,
        );
        insns[openat_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_OPENAT,
            rel_jump(openat_idx, check_openat_idx)?,
            0,
        );
        if let (Some(idx), Some(open_nr), Some((open_start, open_jset))) =
            (open_idx, arch::SYS_OPEN, check_open_pair)
        {
            insns[idx] = bpf_jump(BPF_JMP_JEQ_K, open_nr, rel_jump(idx, open_start)?, 0);
            insns[open_jset] = bpf_jump(
                BPF_JMP_JSET_K,
                OPEN_WRITE_MASK,
                rel_jump(open_jset, ret_eperm_idx)?,
                rel_jump(open_jset, ret_allow_idx)?,
            );
        }

        for idx in allow_patch_indices {
            insns[idx].jt = rel_jump(idx, ret_allow_idx)?;
        }
        insns[default_deny_idx] = bpf_stmt(BPF_JMP_JA, rel_jump(default_deny_idx, ret_eperm_idx)? as u32);
        insns[clone_jset_idx] = bpf_jump(
            BPF_JMP_JSET_K,
            CLONE_THREAD,
            rel_jump(clone_jset_idx, ret_allow_idx)?,
            rel_jump(clone_jset_idx, ret_eperm_idx)?,
        );
        insns[openat_jset_idx] = bpf_jump(
            BPF_JMP_JSET_K,
            OPEN_WRITE_MASK,
            rel_jump(openat_jset_idx, ret_eperm_idx)?,
            rel_jump(openat_jset_idx, ret_allow_idx)?,
        );

        Ok(insns)
    }

    fn apply_seccomp_filter() -> Result<(), String> {
        let filter = build_seccomp_program()?;
        let len = u16::try_from(filter.len())
            .map_err(|_| "seccomp BPF filter length exceeds u16::MAX".to_string())?;
        let prog = SockFprog {
            len,
            filter: filter.as_ptr(),
        };
        syscall(
            arch::SYS_PRCTL,
            [
                PR_SET_SECCOMP,
                SECCOMP_MODE_FILTER,
                (&prog as *const SockFprog) as usize,
                0,
                0,
                0,
            ],
        )
        .map(|_| ())
        .map_err(|e| format!("prctl(PR_SET_SECCOMP) failed: {e}"))
    }

    pub(super) fn apply_sandbox_inner(dir_file: File) -> Result<(), String> {
        set_core_dump_limit_zero()?;
        set_no_new_privs()?;
        apply_landlock(dir_file)?;
        apply_seccomp_filter()?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn eval_seccomp_bpf(prog: &[SockFilter], arch_val: u32, nr: u32, args: [u64; 6]) -> u32 {
            let mut pkt = [0u8; 64];
            pkt[0..4].copy_from_slice(&nr.to_le_bytes());
            pkt[4..8].copy_from_slice(&arch_val.to_le_bytes());
            for (i, arg) in args.iter().enumerate() {
                let off = 16 + i * 8;
                pkt[off..off + 8].copy_from_slice(&arg.to_le_bytes());
            }

            let mut acc: u32 = 0;
            let mut pc: usize = 0;
            while pc < prog.len() {
                let insn = prog[pc];
                match insn.code {
                    BPF_LD_W_ABS => {
                        let off = insn.k as usize;
                        acc = u32::from_le_bytes(pkt[off..off + 4].try_into().unwrap());
                        pc += 1;
                    }
                    BPF_JMP_JA => {
                        pc += 1 + insn.k as usize;
                    }
                    BPF_JMP_JEQ_K => {
                        let jump = if acc == insn.k { insn.jt } else { insn.jf };
                        pc += 1 + jump as usize;
                    }
                    BPF_JMP_JSET_K => {
                        let jump = if (acc & insn.k) != 0 { insn.jt } else { insn.jf };
                        pc += 1 + jump as usize;
                    }
                    BPF_RET_K => return insn.k,
                    other => panic!("unexpected BPF opcode {other:#x}"),
                }
            }
            panic!("BPF program fell off the end");
        }

        #[test]
        fn seccomp_program_enforces_exact_syscall_policy() {
            let prog = build_seccomp_program().expect("seccomp BPF program must build cleanly");
            assert!(prog.len() < 128, "unexpectedly large BPF program: {}", prog.len());
            assert_eq!(
                eval_seccomp_bpf(&prog, 0x1234_5678, 0, [0; 6]),
                SECCOMP_RET_KILL_PROCESS
            );

            let eperm = SECCOMP_RET_ERRNO | EPERM;
            let enosys = SECCOMP_RET_ERRNO | ENOSYS;

            // Allowed core syscalls
            for &nr in arch::ALLOWED_SYSCALLS {
                assert_eq!(
                    eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, nr, [0; 6]),
                    SECCOMP_RET_ALLOW,
                    "allowed syscall {nr} was denied"
                );
            }

            // clone3 -> ENOSYS (forces glibc fallback to clone), clone requires CLONE_THREAD
            assert_eq!(
                eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, arch::SYS_CLONE3, [0; 6]),
                enosys
            );
            assert_eq!(
                eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, arch::SYS_CLONE, [17, 0, 0, 0, 0, 0]),
                eperm
            );
            assert_eq!(
                eval_seccomp_bpf(
                    &prog,
                    arch::AUDIT_ARCH,
                    arch::SYS_CLONE,
                    [CLONE_THREAD as u64 | 0x100, 0, 0, 0, 0, 0]
                ),
                SECCOMP_RET_ALLOW
            );

            // openat read-only vs writable flags
            assert_eq!(
                eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, arch::SYS_OPENAT, [0, 0, 0, 0, 0, 0]),
                SECCOMP_RET_ALLOW
            );
            assert_eq!(
                eval_seccomp_bpf(
                    &prog,
                    arch::AUDIT_ARCH,
                    arch::SYS_OPENAT,
                    [0, 0, O_PATH as u64, 0, 0, 0]
                ),
                SECCOMP_RET_ALLOW
            );
            for bad_flag in [1u64, 2, 3, 0o100, 0o1000, 0o2000, 0o101] {
                assert_eq!(
                    eval_seccomp_bpf(
                        &prog,
                        arch::AUDIT_ARCH,
                        arch::SYS_OPENAT,
                        [0, 0, bad_flag, 0, 0, 0]
                    ),
                    eperm,
                    "writable openat flag {bad_flag:#o} must be denied"
                );
            }

            #[cfg(target_arch = "x86_64")]
            let denied: &[u32] = &[
                18,  // pwrite64
                41,  // socket
                42,  // connect
                43,  // accept
                44,  // sendto
                49,  // bind
                50,  // listen
                57,  // fork
                58,  // vfork
                59,  // execve
                76,  // truncate
                77,  // ftruncate
                82,  // rename
                83,  // mkdir
                84,  // rmdir
                86,  // link
                87,  // unlink
                88,  // symlink
                90,  // chmod
                92,  // chown
                258, // mkdirat
                260, // fchownat
                263, // unlinkat
                264, // renameat
                265, // linkat
                266, // symlinkat
                268, // fchmodat
                288, // accept4
                316, // renameat2
                322, // execveat
            ];
            #[cfg(target_arch = "aarch64")]
            let denied: &[u32] = &[
                34,  // mkdirat
                35,  // unlinkat
                36,  // symlinkat
                37,  // linkat
                38,  // renameat
                45,  // truncate
                46,  // ftruncate
                53,  // fchmodat
                54,  // fchownat
                68,  // pwrite64
                198, // socket
                200, // bind
                201, // listen
                202, // accept
                203, // connect
                206, // sendto
                221, // execve
                242, // accept4
                276, // renameat2
                281, // execveat
            ];
            for &nr in denied {
                assert_eq!(
                    eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, nr, [0; 6]),
                    eperm,
                    "dangerous syscall {nr} must be denied with EPERM"
                );
            }
        }
    }
}
