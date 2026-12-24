"""Semantic-checkpoint-compatible boundary and query-mask recognizers.

The instance models operate on the original face order. A physical edge may also
carry a coaxial flag; it remains a physical edge for boundary supervision.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .decoding import query_ownership
from .step_contour import CONTOUR_VERSION, STEP_CLASSES, StepContourHead, contour_features
from .step_ownership import VERSION as OWNERSHIP_VERSION, OwnershipHead, refine_ownership
from .step_completion import VERSION as COMPLETION_VERSION, CompletionHead, complete_steps


STOCK_ID = 24
UNKNOWN_HOLE_SUBTYPE_ID = 12


def physical_pairs_and_attributes(aag_inputs: dict[str, torch.Tensor]):
    """Return unique undirected physical pairs and mean bidirectional attributes."""
    edges, attrs = aag_inputs["edge_index"], aag_inputs["edge_attr"]
    valid = (attrs[:, 0] > 0.5) & (edges[0] != edges[1])
    edges, attrs = edges[:, valid], attrs[valid]
    if edges.shape[1] == 0:
        return edges.new_empty((2, 0)), attrs.new_empty((0, attrs.shape[-1]))
    canonical = torch.stack((edges.min(dim=0).values, edges.max(dim=0).values), dim=1)
    unique, inverse = torch.unique(canonical, dim=0, sorted=True, return_inverse=True)
    averaged = attrs.new_zeros((len(unique), attrs.shape[-1]))
    averaged.index_add_(0, inverse, attrs)
    counts = torch.bincount(inverse, minlength=len(unique)).to(attrs.dtype)
    return unique.T.contiguous(), averaged / counts.unsqueeze(1)


class TransferRecognizer(nn.Module):
    """Existing five-stream semantic recognizer, preserving state-dict names."""

    def __init__(self, backbone: nn.Module, num_classes: int = 25, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        dim = getattr(backbone, "token_dim", 256)
        self.cls_head = nn.Sequential(
            nn.Linear(2 * dim + 32 + 36 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward_features(self, prep_inputs, aag_inputs, dfs_perm=None, dfs_inv_perm=None, *, face_tokens=None):
        backbone_inputs = {} if face_tokens is None else {"override_face_tokens": face_tokens}
        features = self.backbone(prep_inputs, aag_inputs, dfs_perm, dfs_inv_perm, **backbone_inputs)
        fused = torch.cat(
            [features["gat_tokens"], features["face_context"], prep_inputs["geo"],
             prep_inputs["loop_lrf"], prep_inputs["probe"]], dim=-1,
        )
        return {**features, "semantic_logits": self.cls_head(fused)}

    def forward(self, prep_inputs, aag_inputs, dfs_perm=None, dfs_inv_perm=None):
        return self.forward_features(prep_inputs, aag_inputs, dfs_perm, dfs_inv_perm)["semantic_logits"]


class GeometryFusion(nn.Module):
    """Fuse measured face attributes and sparse relation evidence before the GAT."""

    def __init__(self, dim: int, face_dim: int, edge_dim: int):
        super().__init__()
        if any(size < 2 or size % 2 for size in (face_dim, edge_dim)):
            raise ValueError("Geometry dimensions must contain equal value and validity channels")
        self.face_dim = face_dim
        self.edge_dim = edge_dim
        self.face_encoder = nn.Sequential(nn.Linear(face_dim, dim), nn.GELU())
        self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, dim), nn.GELU())
        self.residual = nn.Linear(2 * dim, dim, bias=False)
        # A copied query checkpoint initially sees exactly its original tokens.
        nn.init.zeros_(self.residual.weight)

    @staticmethod
    def _masked_evidence(evidence, shape, name, tokens):
        if evidence is None or tuple(evidence.shape) != shape:
            raise ValueError(f"{name} must have shape {shape} in the original face/edge order")
        values, validity = evidence.to(device=tokens.device, dtype=tokens.dtype).chunk(2, dim=-1)
        observed = validity > 0.5
        return torch.cat((torch.where(observed, values, 0.0), observed.to(tokens.dtype)), dim=-1), observed.any(-1)

    def forward(self, tokens, edge_index, evidence):
        face, face_observed = self._masked_evidence(
            evidence.get("hole_face_evidence"), (len(tokens), self.face_dim), "hole_face_evidence", tokens,
        )
        edge, edge_observed = self._masked_evidence(
            evidence.get("hole_edge_evidence"), (edge_index.shape[1], self.edge_dim), "hole_edge_evidence", tokens,
        )
        face_embedding = self.face_encoder(face) * face_observed[:, None]
        # Incoming relation embeddings act as messages on the original directed face graph.
        messages = self.edge_encoder(edge) * edge_observed[:, None]
        targets = edge_index[1]
        incoming = messages.new_zeros(tokens.shape)
        incoming.index_add_(0, targets, messages)
        count = messages.new_zeros(len(tokens))
        count.index_add_(0, targets, edge_observed.to(messages.dtype))
        relation_embedding = incoming / count.clamp_min(1)[:, None]
        return tokens + self.residual(torch.cat((face_embedding, relation_embedding), dim=-1))


class InstanceRecognizer(TransferRecognizer):
    """Single-part instance recognizer with a physical boundary auxiliary head.

    ``boundary_logits`` use 1 = cut / different instance. Query classes 0..23
    correspond to machining features; class 24 is a separate ``no_object`` class,
    not a stock instance. Empty face graphs are rejected by the parsing pipeline.
    """

    def __init__(
        self,
        variant: str = "query",
        num_queries: int = 64,
        backbone_kwargs: dict[str, Any] | None = None,
        backbone: nn.Module | None = None,
        dropout: float = 0.1,
        decoder_layers: int = 3,
        use_geometry: bool = True,
        hole_subtypes: bool = True,
        geometry_face_dim: int = 32,
        geometry_edge_dim: int = 12,
        step_contour: dict | None = None,
        step_ownership: dict | None = None,
        step_completion: dict | None = None,
        candidate_refiner: dict | None = None,
        profile_refiner: dict | None = None,
    ):
        if variant not in {"semantic", "boundary", "query", "unified"}:
            raise ValueError("Unsupported recognition variant")
        if num_queries < 1:
            raise ValueError("num_queries must be positive")
        if backbone is None:
            from ..encoding.transformer_encoder import BRepTopologyBackbone

            backbone = BRepTopologyBackbone(**(backbone_kwargs or {}))
        super().__init__(backbone, num_classes=25)
        self.variant = variant
        self.num_queries = num_queries
        self.use_geometry = variant == "unified" and use_geometry
        self.hole_subtypes = variant == "unified" and hole_subtypes
        dim = getattr(backbone, "token_dim", 256)
        if variant != "semantic":
            self.boundary_head = nn.Sequential(
                nn.Linear(2 * dim + 16, 256), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(256, 1),
            )
        self.config = {
            "variant": variant, "num_queries": num_queries,
            "backbone_kwargs": dict(backbone_kwargs or {}),
            "dropout": dropout, "decoder_layers": decoder_layers,
        }
        if variant in {"query", "unified"}:
            self.query_embeddings = nn.Embedding(num_queries, dim)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=dim, nhead=8, dim_feedforward=1024, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.query_decoder = nn.TransformerDecoder(
                decoder_layer, num_layers=decoder_layers, norm=nn.LayerNorm(dim),
            )
            self.query_class_head = nn.Linear(dim, 25)
            self.mask_embedding = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.mask_memory = nn.Linear(dim, dim)
        if variant == "unified":
            self.config.update(use_geometry=self.use_geometry, hole_subtypes=self.hole_subtypes,
                               geometry_face_dim=geometry_face_dim, geometry_edge_dim=geometry_edge_dim)
            if self.use_geometry:
                self.geometry_fusion = GeometryFusion(dim, geometry_face_dim, geometry_edge_dim)
            if self.hole_subtypes:
                self.hole_subtype_head = nn.Linear(dim, UNKNOWN_HOLE_SUBTYPE_ID + 1)
        if step_contour is not None:
            if variant != "unified" or step_contour.get("version") != CONTOUR_VERSION:
                raise ValueError("Unsupported step contour configuration")
            self.config["step_contour"] = dict(step_contour)
            self.step_contour_head = StepContourHead()
            if step_contour.get("ensemble"):
                self.step_boundary_head = StepContourHead()
        if step_ownership is not None:
            if not step_contour or step_ownership.get("version") != OWNERSHIP_VERSION:
                raise ValueError("Step ownership requires the matching unified contour head")
            self.config["step_ownership"] = dict(step_ownership)
            self.ownership_head = OwnershipHead()
        if step_completion is not None:
            if not step_ownership or step_completion.get("version") != COMPLETION_VERSION:
                raise ValueError("Step completion requires the matching ownership model")
            self.config["step_completion"] = dict(step_completion)
            self.completion_head = CompletionHead()
        if candidate_refiner is not None:
            from .feature_candidates import VERSION, CandidateHead
            if not step_completion or candidate_refiner.get("version") != VERSION:
                raise ValueError("Candidate refinement requires a matching solid-local step model")
            self.config["candidate_refiner"] = dict(candidate_refiner)
            self.candidate_heads = nn.ModuleList(
                CandidateHead(candidate_refiner["dim"]) for _ in candidate_refiner["seeds"])
            from .candidate_contour import OutlineHead
            self.outline_heads = nn.ModuleList(
                OutlineHead(candidate_refiner["outline_dim"],candidate_refiner.get("envelope",False))
                for _ in candidate_refiner.get("outline_sha256", []))
        if profile_refiner is not None:
            from .profile_review import ProfileHead, VERSION as PROFILE_VERSION
            from .profile_links import LINK_VERSION
            from .profile_network import ProfileLinks
            contour, links = profile_refiner["contour"], profile_refiner["links"]
            if (not candidate_refiner or not candidate_refiner.get("outline_sha256")
                    or contour["version"] != PROFILE_VERSION or links["version"] != LINK_VERSION
                    or not contour["seeds"] or not links["seeds"]):
                raise ValueError("Profile review requires compatible candidate and membership networks")
            self.config["profile_refiner"] = dict(profile_refiner)
            self.profile_heads = nn.ModuleList(ProfileHead(**contour["spec"]) for _ in contour["seeds"])
            self.link_heads = nn.ModuleList(ProfileLinks(**links["spec"]) for _ in links["seeds"])

    def _step_predictions(self, out, geo, graph, prep=None):
        config = self.config["step_contour"]
        probs, weights, classes, masks = query_ownership(out, config["score_threshold"], config["mask_threshold"])
        if "step_ownership" in self.config and prep is not None and "step_planes" in prep:
            classes, masks = refine_ownership(
                self.ownership_head, {**config, **self.config["step_ownership"]}, prep, graph, out,
                probs, weights, classes, masks)
            if "step_completion" in self.config:
                classes, masks = complete_steps(
                    self.completion_head, self.ownership_head, {**config, **self.config["step_completion"]},
                    prep, graph, out, probs, classes, masks)
        planar = geo[:, 0] > .5
        # A single surviving plane has no internal step angle. Keep the
        # original Query in this case for the two-head candidate.
        ensemble = config.get("ensemble", False)
        supported = ((masks & planar).sum(1) >= (2 if ensemble else 1)) & (~masks & planar).any(1)
        active = supported & ((classes == STEP_CLASSES[0]) | (classes == STEP_CLASSES[1]))
        out["step_contour_masks"] = masks & active[:, None]
        logits = geo.new_zeros((len(classes), 2))
        if ensemble:
            out["step_branch_probs"] = torch.zeros_like(logits)
        if active.any():
            x = contour_features(geo, graph, masks[active])
            scores = self.step_contour_head(x).to(logits.dtype)
            if ensemble:
                # Equal probability mixture. Preserve each branch for review.
                other = self.step_boundary_head(x).to(logits.dtype)
                log_probs = torch.stack((scores, other), dim=1).log_softmax(-1)
                out["step_branch_probs"][active] = log_probs[:, :, 0].exp()
                scores = torch.logsumexp(log_probs, dim=1)
            logits[active] = scores
        out["step_contour_logits"] = logits

    def forward(self, prep_inputs, aag_inputs, dfs_perm=None, dfs_inv_perm=None, diagnostics=False,
                *, geometry_evidence=None):
        face_tokens = None
        if self.use_geometry:
            source = aag_inputs if geometry_evidence is None else geometry_evidence
            tokens = self.backbone.face_tokenizer(prep_inputs)
            face_tokens = self.geometry_fusion(tokens, aag_inputs["edge_index"], source)
        features = self.forward_features(prep_inputs, aag_inputs, dfs_perm, dfs_inv_perm, face_tokens=face_tokens)
        memory = features["face_context"]
        if memory.shape[0] == 0:
            raise ValueError("Cannot recognize instances in a zero-face part")
        pairs, attrs = physical_pairs_and_attributes(aag_inputs)
        out = {
            "semantic_logits": features["semantic_logits"],
            "physical_pairs": pairs,
            "face_context": memory,
        }
        if self.variant != "semantic":
            first, second = memory[pairs[0]], memory[pairs[1]]
            pair_features = torch.cat(((first - second).abs(), first * second, attrs), dim=-1)
            out["boundary_logits"] = self.boundary_head(pair_features).squeeze(-1)
        if self.variant in {"query", "unified"}:
            queries = self.query_decoder(self.query_embeddings.weight.unsqueeze(0), memory.unsqueeze(0))[0]
            out["query_class_logits"] = self.query_class_head(queries)
            out["mask_logits"] = self.mask_embedding(queries) @ self.mask_memory(memory).T
            if self.hole_subtypes:
                out["hole_subtype_logits"] = self.hole_subtype_head(queries)
            if "step_contour" in self.config:
                self._step_predictions(out, prep_inputs["geo"], aag_inputs, prep_inputs)
            if "candidate_refiner" in self.config and "step_planes" in prep_inputs:
                from .decoding import decode_predictions
                from .feature_candidates import score_masks
                cfg = self.config["candidate_refiner"]
                initial = decode_predictions(out, "unified", **cfg["thresholds"])
                out["candidate_rows"] = score_masks(self.candidate_heads, prep_inputs, aag_inputs, out, initial,
                                                    self.outline_heads)
                out["candidate_config"] = cfg
        if diagnostics:
            out.update({key: value for key, value in features.items() if key != "semantic_logits"})
        return out


def load_query_initialization(model: InstanceRecognizer, checkpoint: dict, *, query_resize_seed: int | None = None) -> dict:
    """Initialize unified shared tensors from a compatible fitted query model."""
    config = checkpoint.get("model_config", {})
    if model.variant != "unified" or config.get("variant") != "query" or "model_state_dict" not in checkpoint:
        raise ValueError("Unified initialization requires a query checkpoint with model_config and model_state_dict")
    source_queries = config.get("num_queries", 64)
    resize = source_queries != model.num_queries
    if resize and (query_resize_seed is None or source_queries > model.num_queries):
        raise ValueError("Query checkpoint capacity differs from unified num_queries")
    source_backbone = config.get("backbone_kwargs", {})
    target_backbone = model.config["backbone_kwargs"]
    if source_backbone.get("use_absolute_position", True) != target_backbone.get("use_absolute_position", True):
        raise ValueError("Query checkpoint positional embedding setting differs from unified backbone")
    source, target = checkpoint["model_state_dict"], model.state_dict()
    new_names = {name for name in target if name.startswith(("geometry_fusion.", "hole_subtype_head."))}
    shared_names = set(target) - new_names
    if set(source) != shared_names:
        missing, extra = sorted(shared_names - set(source)), sorted(set(source) - shared_names)
        raise ValueError(f"Incompatible query tensors. Missing: {missing}. Extra: {extra}")
    query_name = "query_embeddings.weight"
    source_embedding = source[query_name]
    if source_embedding.shape != (source_queries, target[query_name].shape[1]):
        raise ValueError("Source query embeddings do not match the recorded architecture")
    if resize:
        generator = torch.Generator(device="cpu").manual_seed(query_resize_seed)
        new_shape = (model.num_queries - source_queries, source_embedding.shape[1])
        extra_queries = torch.randn(new_shape, generator=generator, dtype=source_embedding.dtype)
        source = {**source, query_name: torch.cat((source_embedding.cpu(), extra_queries), dim=0)}
    mismatched = sorted(name for name in shared_names if source[name].shape != target[name].shape)
    if mismatched:
        raise ValueError(f"Incompatible query tensor shapes: {mismatched}")
    model.load_state_dict(source, strict=False)
    metadata = {"copied_tensor_count": len(shared_names), "new_tensor_names": sorted(new_names)}
    if resize:
        metadata["query_resize"] = {"from": source_queries, "to": model.num_queries, "seed": query_resize_seed}
    return metadata


def required_num_queries(instance_counts, minimum: int = 64) -> int:
    """Freeze capacity from training/validation counts, never truncate instances."""
    counts = [int(value) for value in instance_counts]
    needed = max([minimum, *counts])
    if minimum < 1 or any(value < 0 for value in counts):
        raise ValueError("Query capacity and instance counts must be nonnegative")
    return 1 << (needed - 1).bit_length()
