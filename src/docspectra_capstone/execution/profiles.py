"""Versioned built-in execution-profile declarations."""

from __future__ import annotations

from docspectra_capstone.contracts.execution import (
    DataEgressPolicy,
    ExecutionProfile,
    ExecutionProfileId,
    FailurePolicy,
)


def deterministic_profile(profile_id: ExecutionProfileId) -> ExecutionProfile:
    """Return a provider-neutral profile suitable for deterministic fixtures."""

    if profile_id is ExecutionProfileId.PERSONAL_HYBRID:
        return ExecutionProfile(
            profile_id=profile_id,
            profile_schema_version="1.0",
            required_capabilities=["python"],
            optional_capabilities=["local_inference"],
            resource_limits={
                "local_model_working_set_bytes": 16 * 1024**3,
                "max_concurrency": 1,
            },
            allowed_inference_backends=["deterministic_stub"],
            allowed_scheduler_backends=["inline"],
            allowed_artifact_stores=["memory", "local_filesystem"],
            data_egress_policy=DataEgressPolicy.DENY,
            telemetry_requirements=["runtime"],
            failure_policy=FailurePolicy.FAIL_CLOSED,
        )
    if profile_id is ExecutionProfileId.DGX_SPARK:
        return ExecutionProfile(
            profile_id=profile_id,
            profile_schema_version="1.0",
            required_capabilities=["python", "simulated_arm64", "simulated_nvidia"],
            optional_capabilities=["gpu_batching"],
            resource_limits={"max_concurrency": 1},
            allowed_inference_backends=["deterministic_stub"],
            allowed_scheduler_backends=["inline"],
            allowed_artifact_stores=["memory", "local_filesystem"],
            data_egress_policy=DataEgressPolicy.DENY,
            telemetry_requirements=["runtime", "platform.dgx_spark"],
            failure_policy=FailurePolicy.FAIL_CLOSED,
        )
    return ExecutionProfile(
        profile_id=ExecutionProfileId.HPC_RESERVED,
        profile_schema_version="1.0",
        required_capabilities=["site_overlay"],
        optional_capabilities=[],
        resource_limits={},
        allowed_inference_backends=[],
        allowed_scheduler_backends=[],
        allowed_artifact_stores=[],
        data_egress_policy=DataEgressPolicy.DENY,
        telemetry_requirements=[],
        failure_policy=FailurePolicy.FAIL_CLOSED,
        metadata={"runnable": False},
    )
