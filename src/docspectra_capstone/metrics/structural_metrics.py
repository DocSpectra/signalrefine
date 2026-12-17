"""Stage 2 directed-flow and Stage 3 spectral measurements.

The operators and metrics adapt the DocSpectra documentation importer at
f706a194065ab2d840bf735431e3eb3796fb05af. The NumPy/SciPy solver adapts the
DocSpectra spectral analysis software at 00f0148d32ddaa498d744e249ff741837d8dca45.
See THIRD_PARTY_NOTICES.md for the source paths and MIT license.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from docspectra_capstone.artifacts import (
    finalize_manifest,
    sha256_json,
    stable_id,
)
from docspectra_capstone.derivation import metric_observation_id
from docspectra_capstone.contracts import (
    GraphSnapshot,
    MetricConfiguration,
    MetricRecord,
    SpectralDiagnostics,
    SpectralSolverCertificate,
    StructuralCondition,
)
from docspectra_capstone.contracts.core import (
    MetricFamily,
    MetricValueType,
    TargetType,
)
from docspectra_capstone.metrics.provenance import structural_target_provenance

SPECTRAL_POLICY_ID = "spectral_solver_policy_v1"
STAGE2_EVALUATOR_VERSION = "directed-flow-v1"
STAGE3_EVALUATOR_VERSION = "magnetic-spectral-v1"
SPECTRAL_DIAGNOSTICS_SCHEMA_VERSION = "docspectra.spectral_diagnostics.v1"
STAGE2_METRICS = (
    "reachable_node_count",
    "reachable_node_ratio",
    "directed_flow_imbalance",
)
STAGE3_METRICS = (
    "combinatorial_lambda_2",
    "combinatorial_lambda_2_normalized",
    "magnetic_lambda_2",
    "magnetic_spectral_dispersion",
    "magnetic_phase_variance",
    "magnetic_flow_imbalance",
    "magnetic_spectral_gap",
    "magnetic_spectral_diagnostics",
)
_TINY = np.finfo(np.float64).tiny
_EPS = np.finfo(np.float64).eps
_ZERO_CLEANUP = 1e-10
_SPARSE_GUARD = 4
_SPARSE_MAX_GUARD = 32


class SpectralConformanceError(ValueError):
    """Raised when a Stage 3 result cannot pass the accepted policy."""


@dataclass(frozen=True)
class SpectralOperators:
    """Canonical real and complex-Hermitian operators."""

    combinatorial: sp.csr_matrix
    magnetic: sp.csr_matrix
    combinatorial_hash: str
    magnetic_hash: str


@dataclass(frozen=True)
class SpectralSolution:
    """Runtime eigenpairs plus the persisted compact certificate."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    certificate: SpectralSolverCertificate
    operator_norm: float
    residual_norms: np.ndarray


def _blas_lapack_identity() -> dict[str, object]:
    dependencies = getattr(np.__config__, "CONFIG", {}).get(
        "Build Dependencies",
        {},
    )
    identity = {}
    for name in ("blas", "lapack"):
        value = dependencies.get(name, {})
        identity[name] = {
            "name": value.get("name", "unknown"),
            "version": value.get("version", "unknown"),
            "configuration": value.get(
                "openblas configuration",
                "unknown",
            ),
        }
    return identity


def _structural_record(
    *,
    graph_snapshot: GraphSnapshot,
    evaluator_version: str,
    metric_name: str,
    target_type: TargetType,
    target_id: str,
    value: int | float | dict[str, object],
    value_type: MetricValueType,
    created_at: datetime,
    configuration_id: str,
    metadata: dict[str, object] | None = None,
) -> MetricRecord:
    provenance = structural_target_provenance(
        graph_snapshot,
        target_type=target_type,
        target_id=target_id,
    )
    definition_id = stable_id(
        "metric_definition",
        {
            "metric_family": MetricFamily.STRUCTURAL.value,
            "metric_name": metric_name,
            "target_type": target_type.value,
            "evaluator_version": evaluator_version,
        },
    )
    observation_id = metric_observation_id(
        metric_family=MetricFamily.STRUCTURAL.value,
        metric_name=metric_name,
        target_type=target_type.value,
        target_id=target_id,
        value=value,
        value_type=value_type.value,
        evaluator_version=evaluator_version,
        metric_configuration_id=configuration_id,
        corpus_snapshot_id=provenance.corpus_snapshot_id,
        graph_snapshot_id=provenance.graph_snapshot_id,
        target_binding_id=provenance.target_binding_id or "",
    )
    return MetricRecord(
        metric_id=observation_id,
        metric_definition_id=definition_id,
        metric_observation_id=observation_id,
        corpus_id=graph_snapshot.corpus_id,
        metric_family=MetricFamily.STRUCTURAL,
        metric_name=metric_name,
        target_type=target_type,
        target_id=target_id,
        value=value,
        value_type=value_type,
        evaluator_version=evaluator_version,
        created_at=created_at,
        target_provenance=provenance,
        metadata={
            "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
            "metric_configuration_id": configuration_id,
            **(metadata or {}),
        },
    )


def evaluate_stage2_directed_flow_metrics(
    graph_snapshot: GraphSnapshot,
    *,
    metric_configuration: MetricConfiguration,
    created_at: datetime,
) -> list[MetricRecord]:
    """Measure forward reachability and signed local in/out flow balance."""

    if created_at.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    successors = {node_id: set() for node_id in graph_snapshot.node_ids}
    in_degree = {node_id: 0 for node_id in graph_snapshot.node_ids}
    out_degree = {node_id: 0 for node_id in graph_snapshot.node_ids}
    for edge in graph_snapshot.edges:
        source = edge.source_page_node_id
        target = edge.target_page_node_id
        successors[source].add(target)
        out_degree[source] += 1
        in_degree[target] += 1

    records: list[MetricRecord] = []
    denominator = max(len(graph_snapshot.node_ids) - 1, 1)
    for node_id in graph_snapshot.node_ids:
        seen = {node_id}
        queue = deque([node_id])
        while queue:
            current = queue.popleft()
            for target in sorted(successors[current]):
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        reachable = len(seen) - 1
        incident = in_degree[node_id] + out_degree[node_id]
        imbalance = (
            (out_degree[node_id] - in_degree[node_id]) / incident
            if incident
            else 0.0
        )
        values = {
            "reachable_node_count": (reachable, MetricValueType.INTEGER),
            "reachable_node_ratio": (
                reachable / denominator if len(graph_snapshot.node_ids) > 1 else 0.0,
                MetricValueType.FLOAT,
            ),
            "directed_flow_imbalance": (imbalance, MetricValueType.FLOAT),
        }
        for metric_name in STAGE2_METRICS:
            if (
                metric_configuration.enabled_metrics is not None
                and metric_name not in metric_configuration.enabled_metrics
            ):
                continue
            value, value_type = values[metric_name]
            records.append(
                _structural_record(
                    graph_snapshot=graph_snapshot,
                    evaluator_version=STAGE2_EVALUATOR_VERSION,
                    metric_name=metric_name,
                    target_type=TargetType.PAGE,
                    target_id=node_id,
                    value=value,
                    value_type=value_type,
                    created_at=created_at,
                    configuration_id=metric_configuration.configuration_id,
                    metadata={
                        "reachability_direction": "outgoing",
                        "reachability_excludes_self": True,
                        "flow_imbalance_formula": (
                            "(out_degree-in_degree)/"
                            "(out_degree+in_degree)"
                        ),
                    },
                )
            )
    return records


def _operator_hash(
    matrix: sp.csr_matrix,
    *,
    operator_name: str,
    configuration: dict[str, object],
) -> str:
    coo = matrix.tocoo()
    entries = sorted(
        (
            int(row),
            int(column),
            float(np.real(value)),
            float(np.imag(value)),
        )
        for row, column, value in zip(coo.row, coo.col, coo.data, strict=True)
        if value != 0
    )
    return sha256_json(
        {
            "operator_name": operator_name,
            "shape": list(matrix.shape),
            "configuration": configuration,
            "entries": entries,
        }
    )


def build_spectral_operators(
    graph_snapshot: GraphSnapshot,
    *,
    magnetic_charge: float = 0.25,
) -> SpectralOperators:
    """Construct the policy-v1 unnormalized combinatorial and magnetic pair."""

    n = len(graph_snapshot.node_ids)
    index = {
        node_id: position
        for position, node_id in enumerate(graph_snapshot.node_ids)
    }
    directed = {
        (index[edge.source_page_node_id], index[edge.target_page_node_id])
        for edge in graph_snapshot.edges
    }
    undirected_pairs = sorted(
        {tuple(sorted((source, target))) for source, target in directed}
    )

    undirected_rows: list[int] = []
    undirected_columns: list[int] = []
    undirected_values: list[float] = []
    undirected_degree = np.zeros(n, dtype=np.float64)
    magnetic_rows: list[int] = []
    magnetic_columns: list[int] = []
    magnetic_values: list[complex] = []
    magnetic_degree = np.zeros(n, dtype=np.float64)

    for left, right in undirected_pairs:
        undirected_rows.extend((left, right))
        undirected_columns.extend((right, left))
        undirected_values.extend((1.0, 1.0))
        undirected_degree[left] += 1.0
        undirected_degree[right] += 1.0

        left_to_right = 1.0 if (left, right) in directed else 0.0
        right_to_left = 1.0 if (right, left) in directed else 0.0
        weight = 0.5 * (left_to_right + right_to_left)
        flow = left_to_right - right_to_left
        phase = 2.0 * math.pi * magnetic_charge * flow
        value = weight * np.exp(1j * phase)
        magnetic_rows.extend((left, right))
        magnetic_columns.extend((right, left))
        magnetic_values.extend((complex(value), complex(np.conjugate(value))))
        magnetic_degree[left] += weight
        magnetic_degree[right] += weight

    undirected_adjacency = sp.coo_matrix(
        (undirected_values, (undirected_rows, undirected_columns)),
        shape=(n, n),
        dtype=np.float64,
    ).tocsr()
    combinatorial = (
        sp.diags(undirected_degree, dtype=np.float64) - undirected_adjacency
    ).tocsr()
    magnetic_adjacency = sp.coo_matrix(
        (magnetic_values, (magnetic_rows, magnetic_columns)),
        shape=(n, n),
        dtype=np.complex128,
    ).tocsr()
    magnetic = (
        sp.diags(magnetic_degree.astype(np.complex128)) - magnetic_adjacency
    ).tocsr()
    base_config = {
        "policy_id": SPECTRAL_POLICY_ID,
        "normalization": "none",
        "edge_weight": "binary",
    }
    return SpectralOperators(
        combinatorial=combinatorial,
        magnetic=magnetic,
        combinatorial_hash=_operator_hash(
            combinatorial,
            operator_name="unnormalized_combinatorial_laplacian",
            configuration={**base_config, "dtype": "float64"},
        ),
        magnetic_hash=_operator_hash(
            magnetic,
            operator_name="unnormalized_magnetic_laplacian",
            configuration={
                **base_config,
                "dtype": "complex128",
                "magnetic_charge": magnetic_charge,
            },
        ),
    )


def _deterministic_start_vector(
    *,
    graph_snapshot_id: str,
    operator_name: str,
    size: int,
    complex_values: bool,
) -> tuple[np.ndarray, str]:
    values = []
    for index in range(size):
        digest = hashlib.sha256(
            f"{graph_snapshot_id}:{operator_name}:{index}".encode("utf-8")
        ).digest()
        real = int.from_bytes(digest[:8], "big") / (2**64 - 1)
        if complex_values:
            imaginary = int.from_bytes(digest[8:16], "big") / (2**64 - 1)
            values.append(complex(real - 0.5, imaginary - 0.5))
        else:
            values.append(real - 0.5)
    dtype = np.complex128 if complex_values else np.float64
    vector = np.asarray(values, dtype=dtype)
    norm = np.linalg.norm(vector)
    if norm <= _TINY:
        vector = np.arange(1, size + 1, dtype=dtype)
        norm = np.linalg.norm(vector)
    vector = vector / norm
    byte_dtype = "<c16" if complex_values else "<f8"
    vector_hash = hashlib.sha256(
        np.asarray(vector, dtype=byte_dtype).tobytes(order="C")
    ).hexdigest()
    return vector, vector_hash


def _matrix_two_norm(matrix: sp.csr_matrix, *, v0: np.ndarray) -> float:
    if matrix.shape[0] <= 1 or matrix.nnz == 0:
        return 0.0
    try:
        value = spla.eigsh(
            matrix,
            k=1,
            which="LA",
            return_eigenvectors=False,
            v0=v0,
            tol=0.0,
        )[0]
    except spla.ArpackNoConvergence as error:
        raise SpectralConformanceError(
            "sparse norm eigsh did not converge"
        ) from error
    except spla.ArpackError as error:
        raise SpectralConformanceError("sparse norm eigsh failed") from error
    return float(abs(value))


def _hermitian_defect(matrix: sp.csr_matrix, operator_norm: float) -> float:
    difference = (matrix - matrix.getH()).tocsr()
    difference.eliminate_zeros()
    if difference.nnz == 0:
        return 0.0
    dense_difference = difference.toarray()
    return float(
        np.linalg.norm(dense_difference, ord=2) / max(operator_norm, _TINY)
    )


def _residuals(
    matrix: sp.csr_matrix,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    operator_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    residual_norms = []
    betas = []
    for index, eigenvalue in enumerate(eigenvalues):
        vector = eigenvectors[:, index]
        residual = matrix @ vector - eigenvalue * vector
        residual_norm = float(np.linalg.norm(residual, ord=2))
        residual_norms.append(residual_norm)
        betas.append(
            residual_norm
            / max(operator_norm, abs(float(eigenvalue)), _TINY)
        )
    return (
        np.asarray(residual_norms, dtype=np.float64),
        np.asarray(betas, dtype=np.float64),
    )


def _cluster_indices(
    eigenvalues: np.ndarray,
    residual_norms: np.ndarray,
    *,
    dimension: int,
    operator_norm: float,
) -> list[list[int]]:
    if not len(eigenvalues):
        return []
    roundoff = (
        100.0
        * max(dimension, 1)
        * _EPS
        * max(operator_norm, 1.0)
    )
    clusters = [[0]]
    for index, gap in enumerate(np.diff(eigenvalues)):
        uncertainty = (
            residual_norms[index]
            + residual_norms[index + 1]
            + roundoff
        )
        if float(gap) <= float(uncertainty):
            clusters[-1].append(index + 1)
        else:
            clusters.append([index + 1])
    return clusters


def _certificate(
    *,
    matrix: sp.csr_matrix,
    operator_name: str,
    operator_hash: str,
    solver: str,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    requested_k: int,
    ncv: int | None,
    tolerance: float | None,
    max_iterations: int | None,
    initial_vector_hash: str | None,
    operator_norm: float,
    sparse: bool,
) -> tuple[SpectralSolverCertificate, np.ndarray]:
    dimension = matrix.shape[0]
    residual_norms, residual_betas = _residuals(
        matrix,
        eigenvalues,
        eigenvectors,
        operator_norm,
    )
    residual_envelope = (
        max(
            10.0 * float(tolerance or 0.0),
            1000.0 * max(dimension, 1) * _EPS,
        )
        if sparse
        else 1000.0 * max(dimension, 1) * _EPS
    )
    hermitian_envelope = 100.0 * max(dimension, 1) * _EPS
    hermitian_defect = _hermitian_defect(matrix, operator_norm)
    gram = eigenvectors.conj().T @ eigenvectors
    orthogonality_defect = float(
        np.linalg.norm(
            gram - np.eye(eigenvectors.shape[1], dtype=gram.dtype),
            ord=2,
        )
    )
    orthogonality_envelope = max(
        residual_envelope,
        1000.0 * max(dimension, eigenvectors.shape[1], 1) * _EPS,
    )
    clusters = _cluster_indices(
        eigenvalues,
        residual_norms,
        dimension=dimension,
        operator_norm=operator_norm,
    )
    finite = bool(
        np.all(np.isfinite(eigenvalues))
        and np.all(np.isfinite(residual_betas))
    )
    conformance_passed = bool(
        finite
        and (float(np.max(residual_betas)) if len(residual_betas) else 0.0)
        <= residual_envelope
        and hermitian_defect <= hermitian_envelope
        and orthogonality_defect <= orthogonality_envelope
    )
    serialized_eigenvalues = np.array(eigenvalues, copy=True)
    serialized_eigenvalues[
        np.abs(serialized_eigenvalues) < _ZERO_CLEANUP
    ] = 0.0
    certificate = SpectralSolverCertificate(
        operator_name=operator_name,
        operator_hash=operator_hash,
        operator_dtype=str(matrix.dtype),
        solver=solver,
        solver_converged=True,
        requested_k=requested_k,
        returned_count=len(eigenvalues),
        ncv=ncv,
        tolerance=tolerance,
        max_iterations=max_iterations,
        initial_vector_hash=initial_vector_hash,
        eigenvalues=[float(value) for value in serialized_eigenvalues],
        local_gaps=[float(value) for value in np.diff(eigenvalues)],
        residual_betas=[float(value) for value in residual_betas],
        residual_envelope=float(residual_envelope),
        max_residual_beta=(
            float(np.max(residual_betas)) if len(residual_betas) else 0.0
        ),
        hermitian_defect=hermitian_defect,
        hermitian_envelope=float(hermitian_envelope),
        orthogonality_defect=orthogonality_defect,
        orthogonality_envelope=float(orthogonality_envelope),
        clusters=clusters,
        conformance_passed=conformance_passed,
        metadata={
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "blas_lapack_identity": _blas_lapack_identity(),
            "operator_norm_2": operator_norm,
        },
    )
    return certificate, residual_norms


def _sparse_boundary_is_separated(
    eigenvalues: np.ndarray,
    residual_norms: np.ndarray,
    *,
    target_count: int,
    dimension: int,
    operator_norm: float,
) -> bool:
    if target_count >= len(eigenvalues):
        return False
    gap = float(eigenvalues[target_count] - eigenvalues[target_count - 1])
    uncertainty = (
        residual_norms[target_count]
        + residual_norms[target_count - 1]
        + 100.0
        * max(dimension, 1)
        * _EPS
        * max(operator_norm, 1.0)
    )
    return gap > uncertainty


def _refine_clustered_ritz_pairs(
    matrix: sp.csr_matrix,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    *,
    operator_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce an orthonormal Ritz basis inside unresolved solver clusters."""

    residual_norms, _ = _residuals(
        matrix,
        eigenvalues,
        eigenvectors,
        operator_norm,
    )
    clusters = _cluster_indices(
        eigenvalues,
        residual_norms,
        dimension=matrix.shape[0],
        operator_norm=operator_norm,
    )
    refined_values = []
    refined_vectors = []
    for cluster in clusters:
        basis, _ = np.linalg.qr(eigenvectors[:, cluster], mode="reduced")
        projected = basis.conj().T @ (matrix @ basis)
        projected = 0.5 * (projected + projected.conj().T)
        cluster_values, rotation = np.linalg.eigh(projected)
        refined_values.extend(float(value) for value in cluster_values)
        refined_vectors.append(basis @ rotation)
    values = np.asarray(refined_values, dtype=np.float64)
    vectors = np.concatenate(refined_vectors, axis=1)
    order = np.argsort(values, kind="stable")
    return values[order], vectors[:, order]


def _canonicalize_cluster_bases(
    matrix: sp.csr_matrix,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    *,
    operator_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose graph-order-anchored bases and deterministic vector phases."""

    residual_norms, _ = _residuals(
        matrix,
        eigenvalues,
        eigenvectors,
        operator_norm,
    )
    clusters = _cluster_indices(
        eigenvalues,
        residual_norms,
        dimension=matrix.shape[0],
        operator_norm=operator_norm,
    )
    anchor = np.arange(1, matrix.shape[0] + 1, dtype=np.float64)
    anchored_values = []
    anchored_vectors = []
    for cluster in clusters:
        basis, _ = np.linalg.qr(eigenvectors[:, cluster], mode="reduced")
        if len(cluster) > 1:
            projected_anchor = basis.conj().T @ (anchor[:, None] * basis)
            projected_anchor = 0.5 * (
                projected_anchor + projected_anchor.conj().T
            )
            _, rotation = np.linalg.eigh(projected_anchor)
            basis = basis @ rotation
        cluster_pairs = []
        for column in range(basis.shape[1]):
            vector = basis[:, column]
            pivot = int(np.argmax(np.abs(vector)))
            if abs(vector[pivot]) > _TINY:
                vector = vector * np.exp(-1j * np.angle(vector[pivot]))
            value = float(np.real(np.vdot(vector, matrix @ vector)))
            cluster_pairs.append((value, vector))
        cluster_pairs.sort(key=lambda item: item[0])
        anchored_values.extend(item[0] for item in cluster_pairs)
        anchored_vectors.extend(item[1] for item in cluster_pairs)
    return (
        np.asarray(anchored_values, dtype=np.float64),
        np.column_stack(anchored_vectors),
    )


def solve_hermitian_operator(
    matrix: sp.csr_matrix,
    *,
    graph_snapshot_id: str,
    operator_name: str,
    operator_hash: str,
    metric_configuration: MetricConfiguration,
    backend: Literal["auto", "dense", "sparse"] = "auto",
) -> SpectralSolution:
    """Solve and independently certify one policy-v1 Hermitian operator."""

    n = matrix.shape[0]
    if n == 0:
        raise SpectralConformanceError("spectral operators require at least one node")
    target_count = min(
        n,
        max(
            metric_configuration.dispersion_k + 1,
            metric_configuration.phase_k + 1,
            2,
        ),
    )
    use_dense = (
        backend == "dense"
        or (
            backend == "auto"
            and (
                n <= metric_configuration.spectral_dense_threshold
                or n
                <= target_count
                + _SPARSE_GUARD
                + int(np.iscomplexobj(matrix.data))
            )
        )
    )
    if backend == "sparse" and n <= 2:
        raise SpectralConformanceError("sparse eigsh requires at least three nodes")

    if use_dense:
        dense = matrix.toarray()
        reference_values = np.linalg.eigvalsh(dense)
        eigenvalues, eigenvectors = np.linalg.eigh(dense)
        dense_reference_envelope = (
            100.0
            * max(n, 1)
            * _EPS
            * max(float(np.linalg.norm(dense, ord=2)), 1.0)
        )
        if not np.allclose(
            reference_values,
            eigenvalues,
            rtol=0.0,
            atol=dense_reference_envelope,
        ):
            raise SpectralConformanceError(
                f"{operator_name} eigvalsh/eigh dense reference mismatch"
            )
        operator_norm = (
            float(np.max(np.abs(eigenvalues))) if len(eigenvalues) else 0.0
        )
        eigenvalues, eigenvectors = _canonicalize_cluster_bases(
            matrix,
            eigenvalues,
            eigenvectors,
            operator_norm=operator_norm,
        )
        certificate, residual_norms = _certificate(
            matrix=matrix,
            operator_name=operator_name,
            operator_hash=operator_hash,
            solver="numpy.linalg.eigvalsh+eigh",
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            requested_k=n,
            ncv=None,
            tolerance=None,
            max_iterations=None,
            initial_vector_hash=None,
            operator_norm=operator_norm,
            sparse=False,
        )
        solution = SpectralSolution(
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            certificate=certificate,
            operator_norm=operator_norm,
            residual_norms=residual_norms,
        )
    else:
        start, start_hash = _deterministic_start_vector(
            graph_snapshot_id=graph_snapshot_id,
            operator_name=operator_name,
            size=n,
            complex_values=np.iscomplexobj(matrix.data),
        )
        operator_norm = _matrix_two_norm(matrix, v0=start)
        arpack_limit = n - 2 if np.iscomplexobj(matrix.data) else n - 1
        maximum_k = min(arpack_limit, target_count + _SPARSE_MAX_GUARD)
        requested_k = min(arpack_limit, target_count + _SPARSE_GUARD)
        if requested_k <= target_count:
            raise SpectralConformanceError(
                f"{operator_name} sparse resource boundary cannot retain "
                "the required guard eigenpairs"
            )
        while True:
            ncv = min(n, max(2 * requested_k + 1, 20))
            try:
                eigenvalues, eigenvectors = spla.eigsh(
                    matrix,
                    k=requested_k,
                    which="SM",
                    return_eigenvectors=True,
                    v0=start,
                    ncv=ncv,
                    tol=metric_configuration.spectral_solver_tolerance,
                    maxiter=metric_configuration.spectral_max_iterations,
                )
            except spla.ArpackNoConvergence as error:
                raise SpectralConformanceError(
                    f"{operator_name} sparse eigsh did not converge"
                ) from error
            except spla.ArpackError as error:
                raise SpectralConformanceError(
                    f"{operator_name} sparse eigsh failed"
                ) from error
            order = np.argsort(np.real(eigenvalues), kind="stable")
            eigenvalues = np.real(eigenvalues[order]).astype(np.float64)
            eigenvectors = eigenvectors[:, order]
            eigenvalues, eigenvectors = _refine_clustered_ritz_pairs(
                matrix,
                eigenvalues,
                eigenvectors,
                operator_norm=operator_norm,
            )
            eigenvalues, eigenvectors = _canonicalize_cluster_bases(
                matrix,
                eigenvalues,
                eigenvectors,
                operator_norm=operator_norm,
            )
            certificate, residual_norms = _certificate(
                matrix=matrix,
                operator_name=operator_name,
                operator_hash=operator_hash,
                solver="scipy.sparse.linalg.eigsh(which=SM)",
                eigenvalues=eigenvalues,
                eigenvectors=eigenvectors,
                requested_k=requested_k,
                ncv=ncv,
                tolerance=metric_configuration.spectral_solver_tolerance,
                max_iterations=metric_configuration.spectral_max_iterations,
                initial_vector_hash=start_hash,
                operator_norm=operator_norm,
                sparse=True,
            )
            if _sparse_boundary_is_separated(
                eigenvalues,
                residual_norms,
                target_count=target_count,
                dimension=n,
                operator_norm=operator_norm,
            ):
                break
            if requested_k >= maximum_k:
                raise SpectralConformanceError(
                    f"{operator_name} sparse spectrum truncates an unresolved "
                    "repeated or near-degenerate cluster"
                )
            requested_k = min(maximum_k, requested_k + _SPARSE_GUARD)
        solution = SpectralSolution(
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            certificate=certificate,
            operator_norm=operator_norm,
            residual_norms=residual_norms,
        )

    if not solution.certificate.conformance_passed:
        raise SpectralConformanceError(
            f"{operator_name} failed residual, Hermitian, or orthogonality gates"
        )
    return solution


def compare_eigenspaces(
    reference: SpectralSolution,
    candidate: SpectralSolution,
) -> dict[str, object]:
    """Compare overlapping eigenvalues and clustered invariant subspaces."""

    count = min(len(reference.eigenvalues), len(candidate.eigenvalues))
    if count == 0:
        return {
            "passed": True,
            "eigenvalue_max_error": 0.0,
            "projector_max_error": 0.0,
        }
    reference_values = reference.eigenvalues[:count]
    candidate_values = candidate.eigenvalues[:count]
    roundoff = (
        100.0
        * max(reference.eigenvectors.shape[0], 1)
        * _EPS
        * max(reference.operator_norm, candidate.operator_norm, 1.0)
    )
    eigenvalue_errors = np.abs(reference_values - candidate_values)
    eigenvalue_budgets = (
        reference.residual_norms[:count]
        + candidate.residual_norms[:count]
        + roundoff
    )
    eigenvalue_passed = bool(np.all(eigenvalue_errors <= eigenvalue_budgets))

    clusters = _cluster_indices(
        reference_values,
        reference.residual_norms[:count],
        dimension=reference.eigenvectors.shape[0],
        operator_norm=reference.operator_norm,
    )
    projector_errors = []
    for cluster in clusters:
        reference_basis = reference.eigenvectors[:, cluster]
        candidate_basis = candidate.eigenvectors[:, cluster]
        singular_values = np.linalg.svd(
            reference_basis.conj().T @ candidate_basis,
            compute_uv=False,
        )
        projector_error = float(
            math.sqrt(max(0.0, 1.0 - float(np.min(singular_values)) ** 2))
        )
        projector_errors.append(projector_error)
    projector_envelope = max(
        reference.certificate.orthogonality_envelope,
        candidate.certificate.orthogonality_envelope,
        math.sqrt(max(float(np.max(eigenvalue_budgets)), _EPS)),
    )
    projector_passed = bool(
        max(projector_errors, default=0.0) <= projector_envelope
    )
    return {
        "passed": eigenvalue_passed and projector_passed,
        "eigenvalue_max_error": float(np.max(eigenvalue_errors)),
        "eigenvalue_max_budget": float(np.max(eigenvalue_budgets)),
        "projector_max_error": max(projector_errors, default=0.0),
        "projector_envelope": projector_envelope,
        "clusters": clusters,
    }


def _magnetic_phase_metrics(
    graph_snapshot: GraphSnapshot,
    eigenvectors: np.ndarray,
    *,
    phase_k: int,
) -> dict[str, float | bool]:
    if len(graph_snapshot.node_ids) == 0 or eigenvectors.shape[1] <= 1:
        return {
            "available": False,
            "phase_variance": 0.0,
            "flow_imbalance": 0.0,
        }
    upper = min(max(2, phase_k + 1), eigenvectors.shape[1])
    indices = list(range(1, upper))
    basis = eigenvectors[:, indices]
    projector = basis @ basis.conj().T
    node_count = len(graph_snapshot.node_ids)
    anchor_index = np.arange(1, node_count + 1, dtype=np.float64)
    anchor = (
        anchor_index / max(node_count, 1)
        + 1j
        * np.exp(
            2j * np.pi * anchor_index / max(node_count + 1, 2)
        ).imag
    )
    signature = projector @ anchor
    node_phase = np.angle(signature)
    phase_variance = (
        float(1.0 - abs(np.mean(np.exp(1j * node_phase))))
        if indices
        else 0.0
    )
    node_index = {
        node_id: index
        for index, node_id in enumerate(graph_snapshot.node_ids)
    }
    forward = 0
    backward = 0
    for edge in graph_snapshot.edges:
        source = node_index[edge.source_page_node_id]
        target = node_index[edge.target_page_node_id]
        delta = np.angle(np.exp(1j * (node_phase[target] - node_phase[source])))
        if delta >= 0.0:
            forward += 1
        else:
            backward += 1
    total = forward + backward
    return {
        "available": bool(indices),
        "phase_variance": phase_variance,
        "flow_imbalance": (
            abs(forward - backward) / total if total else 0.0
        ),
    }


def _derived_metrics(
    graph_snapshot: GraphSnapshot,
    combinatorial: SpectralSolution,
    magnetic: SpectralSolution,
    *,
    dispersion_k: int,
    phase_k: int,
) -> dict[str, float | bool | int]:
    combinatorial_values = combinatorial.eigenvalues
    magnetic_values = magnetic.eigenvalues
    combinatorial_lambda_2 = (
        float(combinatorial_values[1])
        if len(combinatorial_values) > 1
        else 0.0
    )
    combinatorial_max = combinatorial.operator_norm
    magnetic_lambda_2 = (
        float(abs(magnetic_values[1])) if len(magnetic_values) > 1 else 0.0
    )
    dispersion_upper = min(
        max(2, dispersion_k + 1),
        len(magnetic_values),
    )
    dispersion_values = magnetic_values[1:dispersion_upper]
    spectral_upper = min(
        max(dispersion_k + 1, phase_k + 1, 2),
        len(magnetic_values),
    )
    gaps = np.diff(magnetic_values[:spectral_upper])
    phase = _magnetic_phase_metrics(
        graph_snapshot,
        magnetic.eigenvectors,
        phase_k=phase_k,
    )
    return {
        "combinatorial_lambda_2": combinatorial_lambda_2,
        "combinatorial_lambda_2_normalized": (
            combinatorial_lambda_2 / combinatorial_max
            if combinatorial_max > 0.0
            else 0.0
        ),
        "magnetic_lambda_2": magnetic_lambda_2,
        "magnetic_spectral_dispersion": (
            float(np.std(dispersion_values)) if len(dispersion_values) else 0.0
        ),
        "magnetic_phase_variance": float(phase["phase_variance"]),
        "magnetic_flow_imbalance": float(phase["flow_imbalance"]),
        "magnetic_spectral_gap": float(gaps[0]) if len(gaps) else 0.0,
        "magnetic_mean_spectral_gap": (
            float(np.mean(gaps)) if len(gaps) else 0.0
        ),
        "magnetic_gap_ratio": (
            float(gaps[0] / np.mean(gaps))
            if len(gaps) and float(np.mean(gaps)) > 0.0
            else 0.0
        ),
        "phase_metrics_available": bool(phase["available"]),
    }


def _downstream_stability_check(
    graph_snapshot: GraphSnapshot,
    combinatorial: SpectralSolution,
    magnetic: SpectralSolution,
    *,
    dispersion_k: int,
    phase_k: int,
) -> bool:
    reference = _derived_metrics(
        graph_snapshot,
        combinatorial,
        magnetic,
        dispersion_k=dispersion_k,
        phase_k=phase_k,
    )
    rotations = np.exp(
        1j * np.linspace(0.125, 1.125, magnetic.eigenvectors.shape[1])
    )
    rotated = SpectralSolution(
        eigenvalues=magnetic.eigenvalues,
        eigenvectors=magnetic.eigenvectors * rotations[np.newaxis, :],
        certificate=magnetic.certificate,
        operator_norm=magnetic.operator_norm,
        residual_norms=magnetic.residual_norms,
    )
    candidate = _derived_metrics(
        graph_snapshot,
        combinatorial,
        rotated,
        dispersion_k=dispersion_k,
        phase_k=phase_k,
    )
    for key, value in reference.items():
        other = candidate[key]
        if isinstance(value, bool) or isinstance(value, int):
            if value != other:
                return False
        elif not math.isclose(
            float(value),
            float(other),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            return False
    return True


def compare_downstream_metrics(
    graph_snapshot: GraphSnapshot,
    reference_combinatorial: SpectralSolution,
    reference_magnetic: SpectralSolution,
    candidate_combinatorial: SpectralSolution,
    candidate_magnetic: SpectralSolution,
    *,
    dispersion_k: int,
    phase_k: int,
) -> dict[str, object]:
    """Check backend-independent derived metrics after eigenspace acceptance."""

    reference = _derived_metrics(
        graph_snapshot,
        reference_combinatorial,
        reference_magnetic,
        dispersion_k=dispersion_k,
        phase_k=phase_k,
    )
    candidate = _derived_metrics(
        graph_snapshot,
        candidate_combinatorial,
        candidate_magnetic,
        dispersion_k=dispersion_k,
        phase_k=phase_k,
    )
    differences = {}
    passed = True
    uncertainty = max(
        reference_combinatorial.certificate.residual_envelope,
        reference_magnetic.certificate.residual_envelope,
        candidate_combinatorial.certificate.residual_envelope,
        candidate_magnetic.certificate.residual_envelope,
        1000.0 * max(len(graph_snapshot.node_ids), 1) * _EPS,
    )
    for key, value in reference.items():
        other = candidate[key]
        if isinstance(value, bool) or isinstance(value, int):
            equal = value == other
            difference = 0.0 if equal else 1.0
        else:
            difference = abs(float(value) - float(other))
            equal = difference <= uncertainty * max(
                abs(float(value)),
                abs(float(other)),
                1.0,
            )
        differences[key] = difference
        passed = passed and equal
    return {
        "passed": passed,
        "uncertainty": uncertainty,
        "differences": differences,
    }


def evaluate_stage3_spectral_metrics(
    graph_snapshot: GraphSnapshot,
    *,
    metric_configuration: MetricConfiguration,
    created_at: datetime,
) -> tuple[list[MetricRecord], SpectralDiagnostics]:
    """Solve, certify, and emit the policy-v1 corpus diagnostics."""

    if metric_configuration.structural_condition != StructuralCondition.FULL:
        raise SpectralConformanceError(
            "Stage 3 requires structural_condition=structural_full"
        )
    if metric_configuration.spectral_policy_id != SPECTRAL_POLICY_ID:
        raise SpectralConformanceError(
            f"unsupported spectral policy: {metric_configuration.spectral_policy_id}"
        )
    operators = build_spectral_operators(
        graph_snapshot,
        magnetic_charge=metric_configuration.magnetic_charge,
    )
    combinatorial = solve_hermitian_operator(
        operators.combinatorial,
        graph_snapshot_id=graph_snapshot.graph_snapshot_id,
        operator_name="unnormalized_combinatorial_laplacian",
        operator_hash=operators.combinatorial_hash,
        metric_configuration=metric_configuration,
    )
    magnetic = solve_hermitian_operator(
        operators.magnetic,
        graph_snapshot_id=graph_snapshot.graph_snapshot_id,
        operator_name="unnormalized_magnetic_laplacian",
        operator_hash=operators.magnetic_hash,
        metric_configuration=metric_configuration,
    )
    derived = _derived_metrics(
        graph_snapshot,
        combinatorial,
        magnetic,
        dispersion_k=metric_configuration.dispersion_k,
        phase_k=metric_configuration.phase_k,
    )
    downstream_stability = _downstream_stability_check(
        graph_snapshot,
        combinatorial,
        magnetic,
        dispersion_k=metric_configuration.dispersion_k,
        phase_k=metric_configuration.phase_k,
    )
    conformance_passed = bool(
        combinatorial.certificate.conformance_passed
        and magnetic.certificate.conformance_passed
        and downstream_stability
    )
    if not conformance_passed:
        raise SpectralConformanceError(
            "Stage 3 failed numerical or downstream-stability conformance"
        )
    diagnostics_payload = {
        "schema_version": SPECTRAL_DIAGNOSTICS_SCHEMA_VERSION,
        "diagnostics_id": stable_id(
            "spectral_diagnostics",
            {
                "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
                "metric_configuration_id": (
                    metric_configuration.configuration_id
                ),
                "combinatorial_operator_hash": operators.combinatorial_hash,
                "magnetic_operator_hash": operators.magnetic_hash,
            },
        ),
        "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
        "metric_configuration_id": metric_configuration.configuration_id,
        "policy_id": SPECTRAL_POLICY_ID,
        "structural_condition": StructuralCondition.FULL,
        "magnetic_charge": metric_configuration.magnetic_charge,
        "dispersion_k": metric_configuration.dispersion_k,
        "phase_k": metric_configuration.phase_k,
        "dense_threshold": metric_configuration.spectral_dense_threshold,
        "solver_tolerance": metric_configuration.spectral_solver_tolerance,
        "combinatorial": combinatorial.certificate,
        "magnetic": magnetic.certificate,
        "derived_metrics": derived,
        "downstream_stability_passed": downstream_stability,
        "conformance_passed": conformance_passed,
        "created_at": created_at,
        "manifest_hash": "0" * 64,
        "metadata": {
            "operator_policy": "unnormalized_binary_v1",
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "blas_lapack_identity": _blas_lapack_identity(),
        },
    }
    diagnostics = SpectralDiagnostics.model_validate(
        finalize_manifest(diagnostics_payload)
    )
    summary = {
        "diagnostics_id": diagnostics.diagnostics_id,
        "policy_id": diagnostics.policy_id,
        "conformance_passed": diagnostics.conformance_passed,
        "combinatorial_operator_hash": (
            diagnostics.combinatorial.operator_hash
        ),
        "magnetic_operator_hash": diagnostics.magnetic.operator_hash,
        "combinatorial_solver": diagnostics.combinatorial.solver,
        "magnetic_solver": diagnostics.magnetic.solver,
        "max_residual_beta": max(
            diagnostics.combinatorial.max_residual_beta,
            diagnostics.magnetic.max_residual_beta,
        ),
        "hermitian_defect": diagnostics.magnetic.hermitian_defect,
        "orthogonality_defect": max(
            diagnostics.combinatorial.orthogonality_defect,
            diagnostics.magnetic.orthogonality_defect,
        ),
    }
    values: dict[str, tuple[int | float | dict[str, object], MetricValueType]] = {
        "combinatorial_lambda_2": (
            float(derived["combinatorial_lambda_2"]),
            MetricValueType.FLOAT,
        ),
        "combinatorial_lambda_2_normalized": (
            float(derived["combinatorial_lambda_2_normalized"]),
            MetricValueType.FLOAT,
        ),
        "magnetic_lambda_2": (
            float(derived["magnetic_lambda_2"]),
            MetricValueType.FLOAT,
        ),
        "magnetic_spectral_dispersion": (
            float(derived["magnetic_spectral_dispersion"]),
            MetricValueType.FLOAT,
        ),
        "magnetic_phase_variance": (
            float(derived["magnetic_phase_variance"]),
            MetricValueType.FLOAT,
        ),
        "magnetic_flow_imbalance": (
            float(derived["magnetic_flow_imbalance"]),
            MetricValueType.FLOAT,
        ),
        "magnetic_spectral_gap": (
            float(derived["magnetic_spectral_gap"]),
            MetricValueType.FLOAT,
        ),
        "magnetic_spectral_diagnostics": (
            summary,
            MetricValueType.OBJECT,
        ),
    }
    records = []
    for metric_name in STAGE3_METRICS:
        if (
            metric_configuration.enabled_metrics is not None
            and metric_name not in metric_configuration.enabled_metrics
        ):
            continue
        value, value_type = values[metric_name]
        records.append(
            _structural_record(
                graph_snapshot=graph_snapshot,
                evaluator_version=STAGE3_EVALUATOR_VERSION,
                metric_name=metric_name,
                target_type=TargetType.CORPUS,
                target_id=graph_snapshot.corpus_id,
                value=value,
                value_type=value_type,
                created_at=created_at,
                configuration_id=metric_configuration.configuration_id,
                metadata={
                    "spectral_diagnostics_id": diagnostics.diagnostics_id,
                    "spectral_policy_id": SPECTRAL_POLICY_ID,
                    "structural_condition": (
                        metric_configuration.structural_condition.value
                    ),
                },
            )
        )
    return records, diagnostics
