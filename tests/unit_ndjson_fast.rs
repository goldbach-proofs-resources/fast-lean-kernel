//! Run the full old/new comparison with ARENA_ASSETS set and --release -- --ignored --nocapture.
use fast_lean_kernel::parse::ndjson::parse_ndjson;

#[test]
fn compact_and_reordered_records_share_id_maps() {
    let input = br#"{"str":{"str":"\uD83D\uDE00","pre":0},"in":18446744073709551615}
{"bvar":0,"ie":11}
{"ie":4,"natVal":"18446744073709551616"}
{"app":{"arg":11,"fn":4},"ie":8}
{"const":{"name":18446744073709551615,"us":[]},"ie":1000001}
{"ie":0,"lam":{"binderInfo":"implicit","body":8,"name":0,"type":11}}"#;
    let a = parse_ndjson(input).unwrap();
    assert_eq!(a.num_exprs(), 5);
    assert_eq!(a.cold_bignats[0].to_string(), "18446744073709551616");
    assert!(
        matches!(&a.names[1], fast_lean_kernel::types::NameNode::Str { s, .. } if &**s == "\u{1f600}")
    );
    let mut duplicate = input.to_vec();
    duplicate.extend_from_slice(b"\n{\"bvar\":1,\"ie\":1000001}");
    assert!(parse_ndjson(&duplicate)
        .unwrap_err()
        .detail
        .contains("duplicate expr"));
}

#[test]
fn compact_prefix_never_hides_an_invalid_suffix() {
    for row in [
        br#"{"bvar":01,"ie":0}"#.as_slice(),
        br#"{"bvar":4294967296,"ie":0}"#,
        br#"{"bvar":0,"ie":0}x"#,
        br#"{"bvar":0,"ie":0,"ie":1}"#,
        br#"{"bvar":0,"ie":18446744073709551616}"#,
        br#"{"app":{"arg":0,"fn":0},"ie":1}"#,
        br#"{"in":1,"str":{"pre":0,"str":"\uD800"}}"#,
        b"{\"in\":1,\"str\":{\"pre\":0,\"str\":\"\xff\"}}",
        b"{\"in\":1,\"str\":{\"pre\":0,\"str\":\"a\nb\"}}",
        br#"{"const":{"name":0,"us":[0,]},"ie":0}"#,
        br#"{"ie":0,"lam":{"binderInfo":"default","body":0,"type":0}}"#,
    ] {
        assert_eq!(
            parse_ndjson(row).unwrap_err().code,
            "PARSE_ERROR",
            "{row:?}"
        );
    }
    let nested = format!(
        r#"{{"meta":{{"unknown":{}0{}}}}}"#,
        "[".repeat(1025),
        "]".repeat(1025)
    );
    assert!(parse_ndjson(nested.as_bytes())
        .unwrap_err()
        .detail
        .contains("depth"));
}

#[test]
fn numerical_names_use_the_full_u64_range() {
    use fast_lean_kernel::types::{NameId, NameNode};
    for n in [0, 9_999_999_999, 9_999_999_999_999_999_999, u64::MAX] {
        let row = format!(r#"{{"in":1,"num":{{"i":{n},"pre":0}}}}"#);
        let a = parse_ndjson(row.as_bytes()).unwrap();
        assert_eq!(
            a.names[1],
            NameNode::Num {
                parent: NameId::ANONYMOUS,
                n
            }
        );
    }
}

// Compile the actual pre-optimization parser against the same arena and types.
// This keeps the oracle independently reproducible without maintaining a second
// parser or shipping old parser code in the library.
#[test]
#[ignore = "requires ARENA_ASSETS, git history and a release build"]
fn arena_differential_and_throughput() {
    use std::{env, fs, path::Path, process::Command};
    let assets = fs::canonicalize(env::var_os("ARENA_ASSETS").expect("set ARENA_ASSETS")).unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let rev = "1e00afb7af4f10e7cc753845f98d49f12f28f3da";
    let old = Command::new("git")
        .current_dir(repo)
        .args(["show", &format!("{rev}:src/parse/ndjson.rs")])
        .output()
        .unwrap();
    assert!(
        old.status.success(),
        "fetch baseline {rev}: {}",
        String::from_utf8_lossy(&old.stderr)
    );
    let dir = env::temp_dir().join(format!("ndjson-reference-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("baseline.rs"), old.stdout).unwrap();
    fs::write(
        dir.join("lib.rs"),
        "pub use fast_lean_kernel::{arena, types};\npub mod baseline;\n",
    )
    .unwrap();
    // Reuse the exact dependency constraints, lockfile and release settings.
    let manifest = fs::read_to_string(repo.join("Cargo.toml"))
        .unwrap()
        .replacen(
            "name = \"fast-lean-kernel\"",
            "name = \"ndjson-reference\"",
            1,
        )
        .replace(
            "[dependencies]",
            &format!("[dependencies]\nfast-lean-kernel = {{ path = {repo:?} }}"),
        );
    let suite = repo.join("tests/unit_ndjson_fast.rs");
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            "{manifest}\n[lib]\npath = \"lib.rs\"\n[[bin]]\nname = \"audit\"\npath = {suite:?}\n"
        ),
    )
    .unwrap();
    fs::copy(repo.join("Cargo.lock"), dir.join("Cargo.lock")).unwrap();
    let status = Command::new(env!("CARGO"))
        .current_dir(&dir)
        .args(["run", "--release", "--offline", "--quiet", "--bin", "audit"])
        .env("ARENA_ASSETS", assets)
        .env("CARGO_TARGET_DIR", dir.join("target"))
        .status();
    fs::remove_dir_all(dir).unwrap();
    assert!(status.unwrap().success());
}

#[cfg(not(test))]
fn main() {
    use fast_lean_kernel::arena::intern::GlobalArena;
    use fast_lean_kernel::parse::equiv::compare_common_decls;
    use fast_lean_kernel::types::KernelError;
    use ndjson_reference::baseline;
    use std::{
        fs,
        hint::black_box,
        path::PathBuf,
        time::{Duration, Instant},
    };

    let root = PathBuf::from(std::env::var_os("ARENA_ASSETS").unwrap());
    let mut files = Vec::new();
    let mut rejected = 0;
    for (group, count) in [("good", 140), ("bad", 98)] {
        let mut paths = Vec::new();
        let mut dirs = vec![root.join(group)];
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let kind = entry.file_type().unwrap();
                let path = entry.path();
                if kind.is_dir() {
                    dirs.push(path);
                } else if kind.is_file() && path.extension().is_some_and(|x| x == "ndjson") {
                    paths.push(path);
                }
            }
        }
        assert_eq!(paths.len(), count, "{group}");
        paths.sort();
        for path in paths {
            let bytes = fs::read(&path).unwrap();
            let new = parse_ndjson(&bytes);
            let old = baseline::parse_ndjson(&bytes);
            assert_eq!(new.is_ok(), old.is_ok(), "{}", path.display());
            if group == "good" {
                let a = old.unwrap();
                let b = new.unwrap();
                let report =
                    compare_common_decls(&a, &b).unwrap_or_else(|e| panic!("{path:?}: {e:?}"));
                assert_eq!(
                    (report.matched_decls, report.lhs_only, report.rhs_only),
                    (a.decls.len(), 0, 0),
                    "{path:?}"
                );
                macro_rules! same {
                    ($($field:ident),*) => { $(assert_eq!(a.$field, b.$field, "{path:?}: {}", stringify!($field));)* };
                }
                same!(
                    names,
                    levels,
                    level_has_param,
                    expr_hot,
                    cold_binders,
                    cold_levels,
                    cold_bignats,
                    cold_strings,
                    inductive_blocks,
                    decl_meta,
                    decl_by_name,
                    format_version
                );
                // Decl has no PartialEq. Check the serialized IDs and every field
                // as well as the structural comparison above, in original order.
                assert_eq!(a.decls.len(), b.decls.len(), "{path:?}");
                for (i, (left, right)) in a.decls.iter().zip(&b.decls).enumerate() {
                    assert_eq!(
                        format!("{left:?}"),
                        format!("{right:?}"),
                        "{path:?} decl {i}"
                    );
                }
            } else if old.is_err() {
                rejected += 1;
            }
            files.push((path, bytes));
        }
    }
    println!("140 good arenas matched; 98 bad outcomes matched ({rejected} parser rejections)");
    type Parse = fn(&[u8]) -> Result<GlobalArena, KernelError>;
    let parsers: [Parse; 2] = [baseline::parse_ndjson, parse_ndjson];
    let mut samples = vec![[Vec::new(), Vec::new()]; files.len() + 1];
    let total = files.len();
    // Preloaded bytes, same file order, alternating old/new order, one warm-up pair.
    // Stop each timer before dropping the arena or the error.
    for round in 0..12 {
        for p in [round % 2, 1 - round % 2] {
            let mut sum = Duration::ZERO;
            for (i, (_, bytes)) in files.iter().enumerate() {
                let t = Instant::now();
                let result = black_box(parsers[p](black_box(bytes)));
                let elapsed = t.elapsed();
                drop(result);
                sum += elapsed;
                if round > 0 {
                    samples[i][p].push(elapsed);
                }
            }
            if round > 0 {
                samples[total][p].push(sum);
            }
        }
    }
    let mut top: Vec<_> = (0..total).collect();
    top.sort_by_key(|&i| std::cmp::Reverse(files[i].1.len()));
    top.truncate(3);
    let prelude = files
        .iter()
        .position(|(p, _)| p.ends_with("good/init-prelude.ndjson"))
        .unwrap();
    if !top.contains(&prelude) {
        top.push(prelude);
    }
    top.push(total);
    for i in top {
        let (name, bytes) = if i == total {
            ("all 238", files.iter().map(|f| f.1.len()).sum())
        } else {
            (
                files[i].0.strip_prefix(&root).unwrap().to_str().unwrap(),
                files[i].1.len(),
            )
        };
        let [before, after] = samples[i].each_mut().map(|v| {
            v.sort();
            v[v.len() / 2].as_secs_f64()
        });
        println!(
            "{name}: {bytes} bytes, {:.3} -> {:.3} ms, {:.1} -> {:.1} MiB/s, {:.2}x",
            before * 1000.0,
            after * 1000.0,
            bytes as f64 / 1048576.0 / before,
            bytes as f64 / 1048576.0 / after,
            before / after
        );
    }
}
