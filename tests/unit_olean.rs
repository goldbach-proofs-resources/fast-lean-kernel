use fast_lean_kernel::{
    arena::intern::GlobalArena,
    parse::olean::{load_olean_into_arena, parse_olean_bytes},
};
const BASE: u64 = 0x10000;
fn fixture(version: u8) -> (Vec<u8>, usize) {
    let h = if version == 1 { 56 } else { 88 };
    let mut b = vec![0; h + 8];
    b[..5].copy_from_slice(b"olean");
    b[5] = version;
    b[h - 8..h].copy_from_slice(&BASE.to_le_bytes());
    let array = BASE + b.len() as u64;
    b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
    b.extend([0; 16]);
    let root = b.len();
    b[h..h + 8].copy_from_slice(&(BASE + root as u64).to_le_bytes());
    b.extend([0, 0, 0, 0, if version == 1 { 48 } else { 56 }, 0, 5, 0]);
    for _ in 0..5 {
        b.extend(array.to_le_bytes())
    }
    if version == 2 {
        b.extend([0; 8]);
    }
    (b, root)
}
#[test]
fn empty_modules_and_truncation() {
    for v in [1, 2] {
        let (b, _) = fixture(v);
        let m = parse_olean_bytes(&b).unwrap();
        assert_eq!(m.header.format_version, v);
        assert_eq!(
            load_olean_into_arena(&b, &mut GlobalArena::new())
                .unwrap()
                .constants,
            0
        );
        for end in 0..b.len() {
            assert!(
                parse_olean_bytes(&b[..end]).is_err(),
                "accepted prefix {end}"
            )
        }
    }
}
#[test]
fn invalid_addresses_cycles_and_lengths() {
    let (b, root) = fixture(2);
    for p in [
        0,
        BASE - 8,
        BASE + 3_000,
        BASE + 98,
        BASE + 104,
        BASE + root as u64,
    ] {
        let mut bad = b.clone();
        bad[root + 8..root + 16].copy_from_slice(&p.to_le_bytes());
        assert!(parse_olean_bytes(&bad).is_err())
    }
    let mut bad = b.clone();
    bad[104..120].fill(255);
    assert!(parse_olean_bytes(&bad).is_err());
    let mut bad = b;
    bad[6] = 2;
    assert!(parse_olean_bytes(&bad).is_err());
}
#[test]
#[ignore = "requires LEAN_OLEAN_FIXTURE"]
fn installed_prelude() {
    let path = std::env::var_os("LEAN_OLEAN_FIXTURE")
        .expect("LEAN_OLEAN_FIXTURE must be set when running ignored installed_prelude test");
    let bytes = std::fs::read(path).unwrap();
    let mut arena = GlobalArena::new();
    let start = std::time::Instant::now();
    let stats = load_olean_into_arena(&bytes, &mut arena).unwrap();
    eprintln!("Prelude: {stats:?}, {:?}", start.elapsed());
    assert_eq!(stats.constants, arena.num_decls());
    assert!(stats.constants > 1000 && stats.expr_nodes > 1000);
}

fn ctor(b: &mut Vec<u8>, t: u8, f: &[u64], scalar: &[u8]) -> u64 {
    let p = BASE + b.len() as u64;
    let size = (8 + 8 * f.len() + scalar.len()).next_multiple_of(8);
    b.extend([0, 0, 0, 0, size as u8, 0, f.len() as u8, t]);
    for field in f {
        b.extend(field.to_le_bytes())
    }
    b.extend(scalar);
    b.resize(b.len().next_multiple_of(8), 0);
    p
}
fn singleton(b: &mut Vec<u8>, p: u64) -> u64 {
    let at = BASE + b.len() as u64;
    b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
    for field in [1u64, 1, p] {
        b.extend(field.to_le_bytes())
    }
    at
}
#[test]
fn deep_axiom_and_atomic_failure() {
    for version in [1, 2] {
        let (mut b, root) = fixture(version);
        let mut name = 1;
        for _ in 0..10_000 {
            name = ctor(&mut b, 2, &[name, 3], &[0; 8])
        }
        let names = singleton(&mut b, name);
        let ty = ctor(&mut b, 3, &[1], &[0; 8]);
        let common = ctor(&mut b, 0, &[name, 1, ty], &[]);
        let axiom = ctor(&mut b, 0, &[common], &[0]);
        let info = ctor(&mut b, 0, &[axiom], &[]);
        let constants = singleton(&mut b, info);
        b[root + 16..root + 24].copy_from_slice(&names.to_le_bytes());
        b[root + 24..root + 32].copy_from_slice(&constants.to_le_bytes());
        let mut arena = GlobalArena::new();
        load_olean_into_arena(&b, &mut arena).unwrap();
        assert_eq!(
            (arena.num_decls(), arena.num_names(), arena.num_exprs()),
            (1, 10001, 1)
        );
        b[(axiom - BASE) as usize + 16] = 2;
        assert!(load_olean_into_arena(&b, &mut arena).is_err());
        assert_eq!(
            (arena.num_decls(), arena.num_names(), arena.num_exprs()),
            (1, 10001, 1)
        );
    }
}
