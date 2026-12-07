use fast_lean_kernel::parse::{
    equiv::{compare_common_decls, inspect_common_decls},
    ndjson::parse_ndjson,
    olean_loader::{LoadOptions, OleanSearchPath},
    olean_private::load_module_closure_with_private,
};
use fast_lean_kernel::types::{expr_flags, ExprTag};
use std::{fs, path::PathBuf};
fn search() -> OleanSearchPath {
    OleanSearchPath::new([PathBuf::from(
        std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB"),
    )])
}
#[test]
#[ignore = "requires Lean 4.36.0 and ARENA_ASSETS"]
fn installed_prelude() {
    let (mut a, s) =
        load_module_closure_with_private(&search(), &["Init.Prelude"], LoadOptions::default(), 8)
            .unwrap();
    eprintln!("{s:?}");
    let path = PathBuf::from(std::env::var_os("ARENA_ASSETS").expect("set ARENA_ASSETS"))
        .join("good/init-prelude.ndjson");
    let nd = parse_ndjson(&fs::read(path).unwrap()).unwrap();
    let mut differences = Vec::new();
    let report = inspect_common_decls(&a, &nd, |e| {
        differences.push(e);
        Ok(())
    })
    .unwrap();
    eprintln!("{report:?}; {} raw differences", differences.len());
    assert_eq!(s.private_files_loaded, 1);
    assert!(s.upgraded_stubs >= 246);
    assert_eq!(report.rhs_only, 0);
    assert!(differences
        .iter()
        .all(|e| e.field == "value" && e.detail.contains("let nonDep: lhs true, rhs false")));
    assert_eq!(differences.len(), 21);
    // The default exporter explicitly clears nonDep in every let. Reproduce just
    // that projection in this final read-only comparison, after the strict audit.
    for e in &mut a.expr_hot {
        if e.tag == ExprTag::LetE {
            e.flags &= !expr_flags::NON_DEP_LET
        }
    }
    assert_eq!(
        compare_common_decls(&a, &nd).unwrap().matched_decls,
        nd.num_decls()
    );
}
#[test]
#[ignore = "requires Lean 4.36.0"]
fn installed_init() {
    let (a, s) =
        load_module_closure_with_private(&search(), &["Init"], LoadOptions::default(), 8).unwrap();
    eprintln!(
        "modules={} private={} upgraded={} decls={} exprs={} bytes={} elapsed={:?}",
        s.modules,
        s.private_files_loaded,
        s.upgraded_stubs,
        a.num_decls(),
        a.num_exprs(),
        s.total_bytes,
        s.elapsed
    );
    assert_eq!(s.modules, 668);
    assert_eq!(s.private_files_loaded, s.modules);
    assert!(s.upgraded_stubs >= 246);
    assert_eq!(a.num_decls(), a.decl_meta.len());
    for (i, d) in a.decls.iter().enumerate() {
        assert_eq!(a.get_decl_id(d.name()).unwrap().0 as usize, i)
    }
}

/// Generate the input with Lean 4.36.0's official exporter, redirecting stdout:
/// ```text
/// import LeanExport.Basic
/// open Lean LeanExport in
/// def main : IO Unit := do
///   initSearchPath (← findSysroot)
///   let env ← importModules #[{module := `Init.Prelude}] {}
///   dumpEnv env (some (env.constants.toList.map Prod.fst)) ["--export-mdata", "--export-unsafe"]
/// ```
#[test]
#[ignore = "requires LEAN_INIT_LIB and PRELUDE_PRIVATE_NDJSON from the full private environment"]
fn installed_prelude_lossless() {
    let path = std::env::var_os("PRELUDE_PRIVATE_NDJSON").expect("set PRELUDE_PRIVATE_NDJSON");
    let nd = parse_ndjson(&fs::read(path).unwrap()).unwrap();
    let (arena, s) =
        load_module_closure_with_private(&search(), &["Init.Prelude"], LoadOptions::default(), 8)
            .unwrap();
    let report = compare_common_decls(&arena, &nd).unwrap();
    eprintln!("{} upgrades; {report:?}", s.upgraded_stubs);
    assert_eq!(
        (report.matched_decls, report.lhs_only, report.rhs_only),
        (2352, 0, 0)
    );
    assert_eq!(report.matched_inductive_blocks, nd.inductive_blocks.len());
    assert_eq!(
        report.matched_inductive_blocks,
        arena.inductive_blocks.len()
    );
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = std::env::temp_dir().join(format!(
                "flk-private-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("{e}"),
            }
        }
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn header(version: u8, base: u64) -> Vec<u8> {
    let end = if version == 1 { 56 } else { 88 };
    let mut b = vec![0; end + 8];
    b[..5].copy_from_slice(b"olean");
    b[5] = version;
    b[end - 8..end].copy_from_slice(&base.to_le_bytes());
    b
}
fn empty(version: u8, base: u64) -> (Vec<u8>, u64) {
    let mut bytes = header(version, base);
    let prefix = bytes.len();
    let array = base + prefix as u64;
    bytes.extend([0, 0, 0, 0, 1, 0, 0, 246]);
    bytes.extend([0; 16]);
    let root = base + bytes.len() as u64;
    bytes[prefix - 8..prefix].copy_from_slice(&root.to_le_bytes());
    bytes.extend([0, 0, 0, 0, 48, 0, 5, 0]);
    for _ in 0..5 {
        bytes.extend(array.to_le_bytes())
    }
    (bytes, root)
}
#[test]
fn missing_sidecars_fall_back_for_both_formats() {
    let root = TempDir::new();
    let search = OleanSearchPath::new([&root.0]);
    for version in [1, 2] {
        let (b, _) = empty(version, 0x1000);
        fs::write(root.0.join("Empty.olean"), &b).unwrap();
        let (a, s) =
            load_module_closure_with_private(&search, &["Empty"], LoadOptions::default(), 2)
                .unwrap();
        assert_eq!(
            (s.modules, s.private_files_loaded, s.upgraded_stubs),
            (1, 0, 0)
        );
        assert_eq!(s.total_bytes, b.len() as u64);
        assert_eq!(a.num_decls(), 0);
    }
}
#[test]
fn private_can_reference_server_or_public_objects() {
    let root = TempDir::new();
    let search = OleanSearchPath::new([&root.0]);
    let (public, pub_root) = empty(2, 0x10000);
    fs::write(root.0.join("M.olean"), &public).unwrap();
    let (server, server_root) = empty(2, 0x40000);
    let mut private = header(2, 0x80000);
    let check = || load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1);
    for (root_ptr, with_server) in [(pub_root, false), (server_root, true)] {
        private[88..96].copy_from_slice(&root_ptr.to_le_bytes());
        fs::write(root.0.join("M.olean.private"), &private).unwrap();
        if with_server {
            assert_eq!(check().unwrap_err().code, "olean_format");
            fs::write(root.0.join("M.olean.server"), &server).unwrap();
        }
        assert_eq!(check().unwrap().1.private_files_loaded, 1);
    }
    private[7] = b'X';
    fs::write(root.0.join("M.olean.private"), private).unwrap();
    assert_eq!(check().unwrap_err().code, "olean_toolchain_mismatch");
}
#[cfg(unix)]
#[test]
fn rejects_sidecar_symlink_outside_module_directory() {
    let root = TempDir::new();
    let other = TempDir::new();
    fs::write(root.0.join("M.olean"), empty(2, 0x1000).0).unwrap();
    let target = other.0.join("elsewhere");
    fs::write(&target, []).unwrap();
    std::os::unix::fs::symlink(target, root.0.join("M.olean.private")).unwrap();
    let e = load_module_closure_with_private(
        &OleanSearchPath::new([&root.0]),
        &["M"],
        LoadOptions::default(),
        2,
    )
    .unwrap_err();
    assert_eq!(e.code, "olean_path_escape");
}

#[test]
fn compact_region_boundaries_are_checked_before_lowering() {
    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);
    let (public, root) = empty(2, 0x10000);
    fs::write(dir.0.join("M.olean"), &public).unwrap();
    let load = |private: &[u8]| {
        fs::write(dir.0.join("M.olean.private"), private).unwrap();
        load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 2)
    };
    let base = 0x30000u64;
    let mut private = header(2, base);
    private[88..96].copy_from_slice(&root.to_le_bytes());
    for p in [0x20000u64, root + 2, root + 8, 0x10000] {
        private[88..96].copy_from_slice(&p.to_le_bytes());
        assert_eq!(load(&private).unwrap_err().code, "olean_format");
    }
    private[88..96].copy_from_slice(&root.to_le_bytes());
    private[80..88].copy_from_slice(&0x10058u64.to_le_bytes());
    assert_eq!(load(&private).unwrap_err().code, "olean_format");
    private[80..88].copy_from_slice(&base.to_le_bytes());
    // MPZ payloads belong to their own compact object even when another
    // segment has bytes at the encoded address.
    private.extend([0, 0, 0, 0, 28, 0, 0, 250]);
    private.extend(1i32.to_le_bytes());
    private.extend(1i32.to_le_bytes());
    private.extend((base + 96 + 24).to_le_bytes());
    private.extend([0; 8]);
    assert!(load(&private).is_ok());
    assert_eq!(
        load(&private[..private.len() - 1]).unwrap_err().code,
        "olean_format"
    );
    private[112..120].copy_from_slice(&(root + 8).to_le_bytes());
    assert_eq!(load(&private).unwrap_err().code, "olean_format");
}
#[test]
#[ignore = "requires Lean 4.36.0"]
fn installed_std() {
    let (a, s) =
        load_module_closure_with_private(&search(), &["Std"], LoadOptions::default(), 8).unwrap();
    assert_eq!(
        (
            s.modules,
            s.private_files_loaded,
            s.unique_constants,
            s.upgraded_stubs
        ),
        (994, 994, 111901, 57960)
    );
    assert_eq!(a.num_exprs(), 9795968);
    eprintln!(
        "Std modules={} unique={} upgrades={} exprs={} elapsed={:?}",
        s.modules, s.unique_constants, s.upgraded_stubs, s.expr_nodes, s.elapsed
    );
}
#[test]
fn shared_region_upgrade_checks_the_declaration_signature() {
    fn ctor(bytes: &mut Vec<u8>, base: u64, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let addr = base + bytes.len() as u64;
        let size = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        bytes.extend([0, 0, 0, 0, size as u8, 0, fields.len() as u8, tag]);
        for field in fields {
            bytes.extend(field.to_le_bytes())
        }
        bytes.extend(scalars);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        addr
    }
    fn single(b: &mut Vec<u8>, base: u64, p: u64) -> u64 {
        let addr = base + b.len() as u64;
        b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        for x in [1, 1, p] {
            b.extend(x.to_le_bytes())
        }
        addr
    }
    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);
    let (pb, fb) = (0x10000u64, 0x40000u64);
    let (mut public, root) = empty(2, pb);
    let n = ctor(&mut public, pb, 2, &[1, 3], &[0; 8]);
    let ty = ctor(&mut public, pb, 3, &[1], &[0; 8]);
    let sig = ctor(&mut public, pb, 0, &[n, 1, ty], &[]);
    let ax = ctor(&mut public, pb, 0, &[sig], &[0]);
    let ax = ctor(&mut public, pb, 0, &[ax], &[]);
    let names = single(&mut public, pb, n);
    let constants = single(&mut public, pb, ax);
    let offset = (root - pb) as usize;
    public[offset + 16..offset + 24].copy_from_slice(&names.to_le_bytes());
    public[offset + 24..offset + 32].copy_from_slice(&constants.to_le_bytes());
    fs::write(dir.0.join("M.olean"), &public).unwrap();
    for field in ["match", "type", "level_params"] {
        let (mut private, root) = empty(2, fb);
        let body = ctor(&mut private, fb, 0, &[1], &[0; 8]);
        let list = ctor(&mut private, fb, 1, &[n, 1], &[]);
        let params = if field == "level_params" { list } else { 1 };
        let sig = ctor(
            &mut private,
            fb,
            0,
            &[n, params, if field == "type" { body } else { ty }],
            &[],
        );
        let th = ctor(&mut private, fb, 0, &[sig, body, list], &[]);
        let th = ctor(&mut private, fb, 2, &[th], &[]);
        let constants = single(&mut private, fb, th);
        let offset = (root - fb) as usize;
        private[offset + 16..offset + 24].copy_from_slice(&names.to_le_bytes());
        private[offset + 24..offset + 32].copy_from_slice(&constants.to_le_bytes());
        fs::write(dir.0.join("M.olean.private"), private).unwrap();
        let result = load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 8);
        if field == "match" {
            assert_eq!(result.unwrap().1.upgraded_stubs, 1)
        } else {
            let err = result.unwrap_err();
            assert_eq!(err.code, "olean_private_conflict");
            assert!(
                err.detail.contains("M:") && err.detail.contains(field),
                "{err}"
            );
        }
    }
}
