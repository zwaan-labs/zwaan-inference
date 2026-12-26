//! Multi-GPU and distributed execution planning foundations for Zwaan Inference (Z9).
//!
//! This module provides hardware topology modeling, analytical cost estimation,
//! device-aware multi-GPU placement planning, and deterministic synthetic simulation.
//!
//! Note: `rust-dist` runtime modules (collective/transport/orchestration) merge here in Wave 2.

pub mod cost_model;
pub mod placement;
pub mod simulator;
pub mod topology;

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
