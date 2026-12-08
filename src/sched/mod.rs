//! DAG Dependency-Ready Parallel Work-Stealing Scheduler (M3).
//! OWNER: Role 5 (`perf-racer`).
pub mod dag;
pub use dag::{DagNode, DagStats, DeclDag, DuplicateName, ParallelDagExecutor};
pub mod session_cache;
pub use session_cache::{CacheStats, ClosedExprId, MonotonicSessionCache, RetainStats};
pub mod weighted;
pub use weighted::{compute_node_weights, WeightedDagStats, WeightedSchedule};
