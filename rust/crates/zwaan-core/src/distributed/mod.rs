//! Multi-GPU and distributed execution foundations for Zwaan Inference (Z9).
//!
//! Combines hardware topology modeling, analytical cost estimation, multi-GPU placement
//! planning, deterministic synthetic simulation, and in-process distributed protocol,
//! transport, worker lifecycle, and coordinator primitives.

pub mod coordinator;
pub mod cost_model;
pub mod placement;
pub mod protocol;
pub mod simulator;
pub mod topology;
pub mod transport;
pub mod worker;

pub use cost_model::{
    estimate_placement_cost, ExecutionMode, KvPlacementPolicy, ModelWorkloadSpec,
    PlacementCostBreakdown, PlacementSlice, COST_MODEL_BASIS,
};
pub use placement::{
    plan_multi_device_placement, DeviceAssignment, ExplicitPlacementOverrides,
    MultiDevicePlacementPlan, PlacementError, PlacementStrategy, RejectedCandidate,
};
pub use simulator::{
    canonical_synthetic_scenarios, run_synthetic_matrix, AllocSimError, AllocationReceipt,
    DeviceAllocatorSim, SyntheticScenario, SyntheticScenarioResult, SyntheticSimulationReport,
    SYNTHETIC_MATRIX_SCHEMA_VERSION, SYNTHETIC_WORKLOAD_KIND,
};
pub use topology::{
    BandwidthMetric, BandwidthSource, DeviceClass, DeviceId, DeviceMemoryDomain, DeviceNode,
    HardwareTopology, HostMemoryDomain, PcieLinkInfo, PeerLink, PeerLinkKind, TopologyError,
    BYTES_PER_GIB, BYTES_PER_MIB, DEFAULT_PCIE_DERATE_FACTOR,
};
