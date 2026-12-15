"""Prepare, five-fold development CV, final refit, held-out test and map audit."""
import hashlib
import json
import math
import os
import random
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score
from .graph import build_graph, read_geology, EDGE_NAMES
from .model import RelationKAGAT, target_subgraph, predict_logits
from .preprocess import read_nodes, transform_features
from .quality import export_percentile, write_json
from .sampling import CV_FOLDS, fixed_samples

SCHEMA = "geoka_joint_four_relations_oof_youden"
LEGACY_FIT_PROTOCOL = "fixed_epochs_warmup_cosine_featurewise_imputation"
FIT_PROTOCOL = "fixed_epochs_warmup_cosine_featurewise_imputation_learned_spline_branch_weight"
THRESHOLD_RULE = "maximize_pooled_five_fold_OOF_Youden_J"
LEGACY_THRESHOLD_RULE = "maximize_pooled_three_fold_OOF_Youden_J"
INPUT_KEYS = ["nodes", "template", "geology"]


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in [*INPUT_KEYS, "work"]:
        cfg["paths"][key] = str((path.parent / cfg["paths"][key]).resolve())
    work = Path(cfg["paths"]["work"])
    for key in INPUT_KEYS:
        source = Path(cfg["paths"][key])
        if source == work or work in source.parents:
            raise ValueError("Keep input data outside the run output directory")
    return cfg


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def status(work, stage, state, **details):
    write_json(work / "run_status.json", dict(stage=stage, status=state, **details))


def prepare(cfg):
    work = Path(cfg["paths"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    if (work / "prepared.npz").exists():
        raise FileExistsError("Prepared run exists; use train/predict or a fresh work directory")
    status(work, "prepare", "running")
    try:
        frame = read_nodes(cfg["paths"]["nodes"], cfg["paths"]["template"], cfg["features"])
        samples = fixed_samples(frame, cfg["sampling"], work / "samples.json")
        geology = read_geology(cfg["paths"]["geology"], cfg["paths"]["template"])
        edges, attrs = build_graph(frame, cfg["graph"], geology)
        labels = np.full(len(frame), -1, np.float32)
        labels[samples["positive_nodes"]] = 1
        labels[samples["negative_nodes"]] = 0
        arrays = dict(edge_index=edges, edge_attr=attrs, labels=labels,
                      row=frame.row.to_numpy(), col=frame.col.to_numpy(),
                      development_indices=np.asarray(samples["splits"]["development"], np.int64),
                      test_indices=np.asarray(samples["splits"]["test"], np.int64))
        preprocessing, folds = {}, []
        # Every fold has its own feature matrix, statistics and category vocabulary.
        for fold in samples["folds"]:
            name = f"fold_{fold['number']}"
            x, cardinalities, state = transform_features(frame, cfg["features"], fold["train"])
            arrays[f"{name}_x"] = x
            arrays[f"{name}_train"] = np.asarray(fold["train"], np.int64)
            arrays[f"{name}_validation"] = np.asarray(fold["validation"], np.int64)
            preprocessing[name] = state
            folds.append(dict(number=fold["number"], cardinalities=cardinalities))
        arrays["x"], cardinalities, preprocessing["final"] = transform_features(
            frame, cfg["features"], samples["splits"]["development"])
        np.savez_compressed(work / "prepared.npz", **arrays)
        write_json(work / "preprocessing.json", preprocessing)
        write_json(work / "prepared_metadata.json", dict(
            schema=SCHEMA, continuous_count=len(cfg["features"]["continuous"]),
            cardinalities=cardinalities, folds=folds, missing_count=3,
            edge_names=EDGE_NAMES, features=cfg["features"], graph=cfg["graph"], sampling=cfg["sampling"],
            inputs_sha256={key: sha256(cfg["paths"][key]) for key in INPUT_KEYS},
            artifacts_sha256={name: sha256(work / name) for name in
                              ["prepared.npz", "samples.json", "preprocessing.json"]}))
        status(work, "prepare", "prepared", nodes=len(frame), directed_edges=edges.shape[1], folds=len(folds))
    except Exception as error:
        status(work, "prepare", "failed", error=str(error))
        raise


def load_prepared(cfg, *, fold_count=CV_FOLDS):
    work = Path(cfg["paths"]["work"])
    metadata = json.loads((work / "prepared_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema") != SCHEMA:
        raise ValueError("Incompatible prepared schema; use a fresh work directory")
    if [fold["number"] for fold in metadata["folds"]] != list(range(fold_count)):
        raise ValueError(f"Expected {fold_count} prepared development folds; use a fresh work directory")
    for section in ["features", "graph", "sampling"]:
        if cfg[section] != metadata[section]:
            raise ValueError(f"Prepared {section} configuration changed")
    for key, digest in metadata["inputs_sha256"].items():
        if sha256(cfg["paths"][key]) != digest:
            raise ValueError(f"Private input changed since preparation: {key}")
    for name, digest in metadata["artifacts_sha256"].items():
        if sha256(work / name) != digest:
            raise ValueError(f"Prepared artifact changed: {name}")
    with np.load(work / "prepared.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    return data, metadata


def raw_scores(logits):
    return torch.sigmoid(torch.as_tensor(logits, dtype=torch.float64)).numpy()


def select_youden_threshold(labels, scores):
    """Select once from development OOF scores; never accept test predictions.

    Ties use the highest finite cutoff. Classification always uses score >= cutoff.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or scores.shape != labels.shape or
            not np.array_equal(np.unique(labels), [0, 1])):
        raise ValueError("Youden selection requires aligned binary labels with both classes")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Youden selection requires finite raw scores in [0, 1]")
    fpr, tpr, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    valid = np.isfinite(cutoffs) & (cutoffs >= 0) & (cutoffs <= 1)
    fpr, tpr, cutoffs = fpr[valid], tpr[valid], cutoffs[valid]
    objective = tpr - fpr
    tied = np.flatnonzero(np.isclose(objective, objective.max(), rtol=0, atol=1e-12))
    best = tied[np.argmax(cutoffs[tied])]
    return dict(threshold=float(cutoffs[best]), Youden_J=float(objective[best]),
                sensitivity=float(tpr[best]), specificity=float(1 - fpr[best]),
                rule=THRESHOLD_RULE, tie_break="highest_finite_cutoff", nodes=len(labels),
                outer_test_used=False)


def metrics(labels, logits, threshold):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Classification requires a finite selected threshold in [0, 1]")
    scores = raw_scores(logits)
    predicted = scores >= threshold
    return dict(AUC=float(roc_auc_score(labels, scores)), accuracy=float(accuracy_score(labels, predicted)),
                precision=float(precision_score(labels, predicted, zero_division=0)),
                recall=float(recall_score(labels, predicted, zero_division=0)),
                F1=float(f1_score(labels, predicted, zero_division=0)), threshold=float(threshold),
                threshold_semantics="raw_relative_score_not_map_percentile_or_probability")


def tensors(data, device):
    return (torch.as_tensor(data["x"], device=device),
            torch.as_tensor(data["edge_index"], device=device),
            torch.as_tensor(data["edge_attr"], device=device))


def _training_signature(options):
    return {key: value for key, value in options.items() if key not in {"device", "inference_batch_size"}}


def _seed(options):
    if any(int(options[k]) < 1 for k in ["epochs", "batch_size", "inference_batch_size"]):
        raise ValueError("Training counts must be positive")
    if not 0 <= options.get("label_smoothing", 0.) < 1:
        raise ValueError("label_smoothing must be in [0, 1)")
    if not 0 <= int(options.get("warmup_epochs", 0)) < int(options["epochs"]):
        raise ValueError("warmup_epochs must be nonnegative and less than epochs")
    if not 0 <= options.get("min_lr_ratio", .005) <= 1:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if not math.isfinite(options["learning_rate"]) or options["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(int(options["seed"]))
    np.random.seed(int(options["seed"]))
    torch.manual_seed(int(options["seed"]))
    torch.use_deterministic_algorithms(True)


def _model(meta, settings, device):
    return RelationKAGAT(meta["continuous_count"], meta["cardinalities"], settings).to(device)


def _epoch_learning_rate(peak_lr, epoch, epochs, warmup_epochs, min_lr_ratio):
    """Linearly reach the peak, then cosine-decay to the floor at the final update."""
    if epoch <= warmup_epochs:
        return peak_lr * epoch / warmup_epochs
    decay_start = max(1, warmup_epochs)
    progress = (epoch - decay_start) / max(1, epochs - decay_start)
    cosine = .5 * (1 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1 - min_lr_ratio) * cosine)


def _fit(data, meta, cfg, train_indices, label):
    options = cfg["training"]
    _seed(options)
    epochs = int(options["epochs"])
    warmup_epochs = int(options.get("warmup_epochs", 0))
    min_lr_ratio = options.get("min_lr_ratio", .005)
    peak_lr = options["learning_rate"]
    smoothing = options.get("label_smoothing", 0.)
    spline_l1, spline_smoothness = options.get("spline_l1", 0.), options.get("spline_smoothness", 0.)
    device = torch.device(options["device"])
    x, edges, attrs = tensors(data, device)
    labels = torch.as_tensor(data["labels"], device=device)
    model = _model(meta, cfg["model"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=options["weight_decay"])
    history = []
    rng = np.random.default_rng(int(options["seed"]))
    for epoch in range(1, epochs + 1):
        lr = _epoch_learning_rate(peak_lr, epoch, epochs, warmup_epochs, min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = rng.permutation(train_indices)
        total_loss = 0.
        optimizer.zero_grad()
        for start in range(0, len(order), options["batch_size"]):
            ids = order[start:start + options["batch_size"]]
            xx, ee, aa, selected = target_subgraph(x, edges, attrs, ids)
            logits = model(xx, ee, aa)[selected]
            truth = labels[torch.as_tensor(ids, device=device)]
            if smoothing:
                truth = truth * (1 - smoothing) + .5 * smoothing
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth, reduction="sum") / len(order)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            total_loss += float(loss.detach())
        regularization = 0.
        if spline_l1 or spline_smoothness:
            l1, smooth = model.regularization()
            penalty = spline_l1 * l1 + spline_smoothness * smooth
            penalty.backward()
            regularization = float(penalty.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), options["clip_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(epoch=epoch, loss=total_loss, regularization=regularization, learning_rate=lr))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{label} epoch={epoch} loss={total_loss:.5f} lr={lr:.6g}", flush=True)
    return model, history


def _binding(cfg, work, *, fit_protocol=FIT_PROTOCOL, threshold_rule=THRESHOLD_RULE):
    return dict(method=SCHEMA, fit_protocol=fit_protocol, threshold_rule=threshold_rule,
                model_settings=cfg["model"], training_settings=_training_signature(cfg["training"]),
                prepared_sha256=sha256(work / "prepared.npz"),
                metadata_sha256=sha256(work / "prepared_metadata.json"))


def _read_cv(cfg, work, *, fit_protocol=FIT_PROTOCOL, threshold_rule=THRESHOLD_RULE):
    folder = work / "cross_validation"
    result = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if result["binding"] != _binding(cfg, work, fit_protocol=fit_protocol, threshold_rule=threshold_rule):
        raise ValueError("Cross-validation/input/configuration mismatch; use a fresh work directory")
    for name, digest in result["artifacts_sha256"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Cross-validation artifact changed: {name}")
    with np.load(folder / "oof.npz", allow_pickle=False) as oof:
        expected = dict(select_youden_threshold(oof["labels"], oof["raw_scores"]), rule=threshold_rule)
    if result.get("threshold_selection") != expected:
        raise ValueError("Cross-validation threshold changed or was not selected from development OOF scores")
    return result


def cross_validate(cfg):
    work = Path(cfg["paths"]["work"])
    folder = work / "cross_validation"
    if (folder / "summary.json").exists():
        load_prepared(cfg)
        return _read_cv(cfg, work)
    status(work, "cross_validate", "running")
    try:
        data, meta = load_prepared(cfg)
        folder.mkdir(exist_ok=False)
        oof = np.full(len(data["labels"]), np.nan)
        results, artifacts = [], []
        for fold in meta["folds"]:
            name = f"fold_{fold['number']}"
            fold_data = dict(data, x=data[f"{name}_x"])
            fold_meta = dict(meta, cardinalities=fold["cardinalities"])
            train_ids, valid_ids = data[f"{name}_train"], data[f"{name}_validation"]
            model, history = _fit(fold_data, fold_meta, cfg, train_ids, name)
            x, edges, attrs = tensors(fold_data, torch.device(cfg["training"]["device"]))
            logits = predict_logits(model, x, edges, attrs, valid_ids, cfg["training"]["inference_batch_size"])
            if np.isfinite(oof[valid_ids]).any():
                raise ValueError("Duplicate OOF validation nodes")
            oof[valid_ids] = logits.numpy()
            results.append(dict(number=fold["number"], epochs=len(history), train_nodes=len(train_ids),
                                validation_nodes=len(valid_ids)))
            torch.save(dict(state_dict=model.cpu().state_dict(),
                            fold=fold["number"], cardinalities=fold["cardinalities"],
                            binding=_binding(cfg, work)), folder / f"{name}.pt")
            write_json(folder / f"{name}_history.json", history)
            artifacts.extend([f"{name}.pt", f"{name}_history.json"])
        dev = data["development_indices"]
        if not np.isfinite(oof[dev]).all() or np.isfinite(oof[data["test_indices"]]).any():
            raise ValueError("Invalid OOF coverage or outer-test leakage")
        development_labels = data["labels"][dev]
        development_scores = raw_scores(oof[dev])
        np.savez_compressed(folder / "oof.npz", node_indices=dev, labels=development_labels,
                            raw_scores=development_scores)
        artifacts.append("oof.npz")
        selection = select_youden_threshold(development_labels, development_scores)
        threshold = selection["threshold"]
        for fold in results:
            valid = data[f"fold_{fold['number']}_validation"]
            fold["metrics"] = metrics(data["labels"][valid], oof[valid], threshold)
        write_json(folder / "threshold_selection.json", selection)
        artifacts.append("threshold_selection.json")
        auc = [fold["metrics"]["AUC"] for fold in results]
        result = dict(binding=_binding(cfg, work), folds=results, mean_fold_AUC=float(np.mean(auc)),
                      std_fold_AUC=float(np.std(auc)), threshold_selection=selection,
                      pooled_OOF_metrics=metrics(data["labels"][dev], oof[dev], threshold),
                      refit_epochs=int(cfg["training"]["epochs"]), refit_rule="fixed_configured_epoch_count",
                      outer_test_used=False,
                      artifacts_sha256={name: sha256(folder / name) for name in artifacts})
        write_json(folder / "summary.json", result)
        status(work, "cross_validate", "cross_validated", folds=len(results), refit_epochs=result["refit_epochs"])
        return result
    except Exception as error:
        status(work, "cross_validate", "failed", error=str(error))
        raise


def train(cfg):
    work = Path(cfg["paths"]["work"])
    if (work / "model.pt").exists():
        raise FileExistsError("Model already exists; refusing to overwrite completed training")
    try:
        cv = cross_validate(cfg)
        status(work, "train", "running")
        data, meta = load_prepared(cfg)
        model, history = _fit(data, meta, cfg, data["development_indices"], "final")
        epochs = len(history)
        x, edges, attrs = tensors(data, torch.device(cfg["training"]["device"]))
        logits = predict_logits(model, x, edges, attrs, data["test_indices"], cfg["training"]["inference_batch_size"])
        threshold = cv["threshold_selection"]["threshold"]
        result = metrics(data["labels"][data["test_indices"]], logits, threshold)
        result["threshold_selection_rule"] = THRESHOLD_RULE
        torch.save(dict(state_dict=model.cpu().state_dict(),
                        binding=_binding(cfg, work), epochs=epochs, classification_threshold=threshold,
                        cv_summary_sha256=sha256(work / "cross_validation/summary.json")), work / "model.pt")
        write_json(work / "training_history.json", history)
        write_json(work / "test_metrics.json", result)
        status(work, "train", "trained", refit_epochs=epochs, outer_test_evaluated_once=True,
               note="Raster release gate has not yet run")
        return result
    except Exception as error:
        status(work, "train", "failed", error=str(error))
        raise


def predict(cfg):
    work = Path(cfg["paths"]["work"])
    if any((work / "prediction").glob("*.tif")):
        raise FileExistsError("Existing prediction raster; inspect its status instead of overwriting")
    status(work, "predict", "running")
    try:
        checkpoint = torch.load(work / "model.pt", map_location="cpu", weights_only=True)
        fit_protocol = checkpoint["binding"].get("fit_protocol")
        if fit_protocol not in (FIT_PROTOCOL, LEGACY_FIT_PROTOCOL):
            raise ValueError("Unsupported checkpoint training protocol")
        threshold_rule = checkpoint["binding"].get("threshold_rule")
        if (threshold_rule not in (THRESHOLD_RULE, LEGACY_THRESHOLD_RULE) or
                (fit_protocol == LEGACY_FIT_PROTOCOL and threshold_rule != LEGACY_THRESHOLD_RULE)):
            raise ValueError("Unsupported checkpoint threshold rule")
        fold_count = 3 if threshold_rule == LEGACY_THRESHOLD_RULE else CV_FOLDS
        data, meta = load_prepared(cfg, fold_count=fold_count)
        cv = _read_cv(cfg, work, fit_protocol=fit_protocol, threshold_rule=threshold_rule)
        if (checkpoint["binding"] != _binding(cfg, work, fit_protocol=fit_protocol, threshold_rule=threshold_rule) or
                checkpoint["cv_summary_sha256"] != sha256(work / "cross_validation/summary.json") or
                checkpoint.get("classification_threshold") != cv["threshold_selection"]["threshold"]):
            raise ValueError("Checkpoint/input/configuration mismatch")
        device = torch.device(cfg["training"]["device"])
        model = _model(meta, cfg["model"], device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        x, edges, attrs = tensors(data, device)
        logits = predict_logits(model, x, edges, attrs, np.arange(len(x)), cfg["training"]["inference_batch_size"])
        raw = torch.sigmoid(logits).numpy()
        output = export_percentile(cfg["paths"]["template"], data["row"], data["col"], raw, work / "prediction")
        status(work, "predict", "complete", raster=output.name, semantics="relative_area_percentile_not_probability")
    except Exception as error:
        status(work, "predict", "failed", error=str(error))
        raise
