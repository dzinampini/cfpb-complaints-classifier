"""End-to-end ML experiment orchestrator tying together all pipeline modules.
"""

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

import evaluate
import load_data
import parallel_loss
import split_data
import tfidf
import trainer


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = load_data.DEFAULT_DATA_DIR
DEFAULT_RAW_FILE = load_data.DEFAULT_RAW_FILE
DEFAULT_TRACE_DIR = trainer.DEFAULT_TRACE_DIR
DEFAULT_MODEL_FILENAME = trainer.DEFAULT_MODEL_FILENAME


def build_pipeline_modular(config: dict[str, Any]) -> Pipeline:
    """Assemble the scikit-learn Pipeline using tfidf.py and trainer.py parameter rules."""
    model_cfg = config["model"]
    if model_cfg.get("type") != "Pipeline":
        raise ValueError(f"Unsupported model type '{model_cfg.get('type')}'. Expected 'Pipeline'.")

    steps_cfg = model_cfg.get("steps")
    if not isinstance(steps_cfg, list) or not steps_cfg:
        raise ValueError("Config 'model.steps' must be a non-empty list of pipeline steps.")

    pipeline_steps = []
    for step in steps_cfg:
        step_name = step.get("name")
        step_type = step.get("type")
        step_params = step.get("parameters") or {}

        if not step_name or not step_type:
            raise ValueError(f"Each pipeline step must specify 'name' and 'type'. Got: {step}")

        if step_type == "TfidfVectorizer":
            estimator = tfidf.build_tfidf_vectorizer(step_params)
        elif step_type == "LogisticRegression":
            normalized = trainer.normalize_step_params("LogisticRegression", step_params)
            estimator = LogisticRegression(**normalized)
        else:
            raise ValueError(
                f"Unsupported step type '{step_type}' for step '{step_name}'. "
                "Supported types: TfidfVectorizer, LogisticRegression"
            )

        pipeline_steps.append((step_name, estimator))

    return Pipeline(pipeline_steps)


def run_experiment(
    run_dir: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_file: Path = DEFAULT_RAW_FILE,
    model_filename: str = DEFAULT_MODEL_FILENAME,
    trace_dir: Path = DEFAULT_TRACE_DIR,
    log_every_iters: int = trainer.DEFAULT_LOG_EVERY_ITERS,
    run_split_data: bool = False,
    eval_test: bool = False,
    n_threads: int | None = None,
    force_split: bool = False,
    dedup_training_rows: bool = True,
) -> dict[str, Any]:
    """Orchestrate data prep, feature extraction, training, validation, and optional test evaluation."""
    config_path = run_dir / trainer.CONFIG_FILENAME
    log_path = run_dir / trainer.LOG_FILENAME
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    trace_id = f"{run_dir.name}_{run_ts}"
    trace_path = trace_dir / f"{trace_id}.jsonl"

    logger = trainer.setup_logging(log_path)
    trace = trainer.TraceRecorder(
        trace_path=trace_path,
        run_name=run_dir.name,
        trace_id=trace_id,
        logger=logger,
    )
    run_start_time = time.time()

    # Peek at config to see if evaluation.run_test is enabled in YAML
    config_preview = trainer.load_config(config_path)
    eval_cfg = config_preview.get("evaluation") or {}
    should_eval_test = bool(eval_test or eval_cfg.get("run_test", False))
    total_steps = 11 if should_eval_test else 10
    if run_split_data:
        total_steps += 1

    step_num = 0

    def next_step() -> int:
        nonlocal step_num
        step_num += 1
        return step_num

    logger.info("Starting orchestrated experiment '%s' (trace_id=%s)", run_dir.name, trace_id)
    logger.info("Run directory:   %s", run_dir)
    logger.info("Config file:     %s", config_path)
    logger.info("Data directory:  %s", data_dir)
    logger.info("Evaluate test:   %s", should_eval_test)
    logger.info("Training log:    %s", log_path)
    logger.info("Execution trace: %s", trace_path)

    trace.emit(
        "run_start",
        orchestrator="experiment.py",
        run_dir=str(run_dir),
        config_path=str(config_path),
        data_dir=str(data_dir),
        log_path=str(log_path),
        trace_path=str(trace_path),
        run_split_data=run_split_data,
        eval_test=should_eval_test,
        pid=os.getpid(),
        python_version=sys.version.split()[0],
    )

    summary: dict[str, Any] = {"run_name": run_dir.name, "trace_id": trace_id}

    try:
        # Optional Step: Split raw dataset into chronological processed CSVs
        if run_split_data:
            with trace.step("split_data", next_step(), total=total_steps) as details:
                details["raw_file"] = str(raw_file)
                details["output_dir"] = str(data_dir)
                if not force_split and split_data.split_is_up_to_date(raw_file=raw_file, output_dir=data_dir):
                    details["skipped_up_to_date"] = True
                    logger.info(
                        "Processed splits in %s are already up to date with %s (same raw file, "
                        "cutoffs and split code); skipping re-split. Use --force-split to regenerate.",
                        data_dir,
                        raw_file,
                    )
                else:
                    details["skipped_up_to_date"] = False
                    logger.info("Running chronological dataset split from %s -> %s", raw_file, data_dir)
                    split_data.split_dataset(raw_file=raw_file, output_dir=data_dir)

        # Load & parse config
        with trace.step("load_config", next_step(), total=total_steps) as details:
            config = config_preview
            filter_cfg = load_data.get_training_filter_config(config)
            sw_cfg = load_data.get_sample_weighting_config(config)
            details["training_filter"] = filter_cfg
            details["sample_weighting"] = sw_cfg
            logger.info("Loaded config.yaml successfully.")

        # Load raw processed training split
        with trace.step("load_training_data", next_step(), total=total_steps) as details:
            train_df = load_data.load_training_data(data_dir=data_dir, include_date=True)
            details["raw_training_records"] = len(train_df)
            logger.info("Raw training records: %s", f"{len(train_df):,}")

        # Filter pre-2018 / retired classes
        with trace.step("filter_training_data", next_step(), total=total_steps) as details:
            train_df, filter_stats = load_data.filter_training_data(train_df, filter_cfg, logger)
            details.update(filter_stats)

        # Load validation split
        with trace.step("load_validation_data", next_step(), total=total_steps) as details:
            val_df = load_data.load_validation_data(data_dir=data_dir, include_date=False)
            details["validation_records"] = len(val_df)
            logger.info("Validation records: %s", f"{len(val_df):,}")

        X_train = train_df[load_data.TEXT_COL].astype(str)
        y_train = train_df[load_data.TARGET_COL]
        train_dates = train_df[load_data.DATE_COL]

        X_val = val_df[load_data.TEXT_COL].astype(str)
        y_val = val_df[load_data.TARGET_COL]

        # Build modular Pipeline
        with trace.step("build_pipeline", next_step(), total=total_steps) as details:
            model = build_pipeline_modular(config)
            feature_pipeline = model[:-1]
            classifier = model[-1]
            details["pipeline_steps"] = [
                {"name": name, "type": type(est).__name__} for name, est in model.steps
            ]
            logger.info("Pipeline:\n%s", model)

            if (
                sw_cfg["tempered_class_weight"].get("enabled")
                and getattr(classifier, "class_weight", None) is not None
            ):
                logger.warning(
                    "Both classifier.class_weight (%r) and tempered_class_weight are active; "
                    "consider setting class_weight: null in config.yaml to avoid double-weighting.",
                    classifier.class_weight,
                )

        # Compute gap-aware recency + tempered class sample weights
        with trace.step("compute_sample_weights", next_step(), total=total_steps) as details:
            sample_weights, sw_stats = load_data.compute_sample_weights(
                dates=train_dates,
                y=y_train,
                sw_cfg=sw_cfg,
                logger=logger,
            )
            details.update(sw_stats)

        # Group exact duplicate (narrative, label) rows now, while texts are cheap to hash.
        train_inverse = (
            load_data.duplicate_row_groups(X_train, y_train) if dedup_training_rows else None
        )

        # Fit & transform TF-IDF features (single pass on X_train)
        training_start_time = time.time()
        with trace.step("fit_transform_features", next_step(), total=total_steps) as details:
            X_train_transformed = tfidf.fit_transform_features(feature_pipeline, X_train, y_train)
            details["feature_matrix_shape"] = list(X_train_transformed.shape)
            details["feature_matrix_dtype"] = str(X_train_transformed.dtype)
            if hasattr(X_train_transformed, "nnz"):
                details["feature_matrix_nnz"] = int(X_train_transformed.nnz)
            logger.info(
                "Feature matrix shape: %s, dtype: %s%s",
                X_train_transformed.shape,
                X_train_transformed.dtype,
                f", nnz: {X_train_transformed.nnz:,}" if hasattr(X_train_transformed, "nnz") else "",
            )

        # Collapse exact duplicate (narrative, label) rows into single weighted rows.
        # Same objective & gradient (weights are summed), ~19% fewer rows per L-BFGS pass.
        n_train_rows = X_train_transformed.shape[0]
        fit_y, fit_weights = y_train, sample_weights
        if train_inverse is not None:
            X_train_transformed, fit_y, fit_weights, dedup_stats = load_data.aggregate_duplicate_rows(
                X_train_transformed, train_inverse, y_train, sample_weights
            )
            logger.info(
                "Merged %s exact duplicate (narrative, label) training rows into weighted rows: "
                "%s -> %s rows, nnz %s (identical weighted objective).",
                f"{dedup_stats['duplicate_rows_merged']:,}",
                f"{dedup_stats['rows_before_dedup']:,}",
                f"{dedup_stats['rows_after_dedup']:,}",
                f"{dedup_stats['nnz_after_dedup']:,}",
            )
            trace.emit("dedup_training_rows", **dedup_stats)
            summary["dedup"] = dedup_stats
        # Raw training texts are no longer needed; free them before the memory-heavy solver.
        del train_df, X_train

        # Train classifier with live L-BFGS iteration progress tracking
        with trace.step("fit_classifier", next_step(), total=total_steps) as details:
            solver_name = getattr(classifier, "solver", None)
            max_iter = int(getattr(classifier, "max_iter", trainer.DEFAULT_LOGREG_MAX_ITER))
            callback_attached = False

            if (
                trainer._SklearnFitCallback is not None
                and solver_name == "lbfgs"
                and hasattr(classifier, "set_callbacks")
            ):
                progress_cb = trainer.LbfgsProgressCallback(
                    max_iter=max_iter,
                    log_every=log_every_iters,
                    logger=logger,
                    trace=trace,
                )
                classifier.set_callbacks(progress_cb)
                callback_attached = True
                logger.info(
                    "Attached live L-BFGS iteration logger (every %d iterations, max_iter=%d).",
                    log_every_iters,
                    max_iter,
                )

            try:
                with trainer.capture_solver_output(logger), parallel_loss.threaded_loss_gradient(
                    n_threads
                ) as grad_threads:
                    logger.info(
                        "Computing L-BFGS loss/gradient on %d thread(s) (same objective and solver).",
                        grad_threads,
                    )
                    details["gradient_threads"] = grad_threads
                    if fit_weights is not None:
                        classifier.fit(X_train_transformed, fit_y, sample_weight=fit_weights)
                    else:
                        classifier.fit(X_train_transformed, fit_y)
            finally:
                if callback_attached:
                    classifier.set_callbacks()

            training_time = time.time() - training_start_time
            details["solver"] = solver_name
            details["total_training_time_seconds"] = round(training_time, 4)
            details["classes"] = [str(c) for c in model.classes_]
            if hasattr(classifier, "n_iter_"):
                details["solver_iterations"] = classifier.n_iter_.tolist()
                logger.info("Solver finished after %s iterations.", classifier.n_iter_.tolist())
            logger.info("Total training time: %.2f minutes", training_time / 60.0)

        # Evaluate on validation split
        with trace.step("evaluate_validation", next_step(), total=total_steps) as details:
            val_metrics = evaluate.evaluate_model_on_split(
                model=model,
                X_texts=X_val,
                y_true=y_val,
                n_jobs=n_threads,
            )
            train_probabilities = classifier.predict_proba(X_train_transformed)
            if train_inverse is not None:
                # expand back to one row per original training record (unweighted log loss)
                train_probabilities = train_probabilities[train_inverse]
            assert train_probabilities.shape[0] == n_train_rows
            train_loss = float(log_loss(y_train, train_probabilities, labels=model.classes_))

            logger.info("=" * 60)
            logger.info("VALIDATION RESULTS")
            logger.info("=" * 60)
            logger.info("Accuracy:             %.4f", val_metrics["accuracy"])
            logger.info("Macro F1:             %.4f", val_metrics["macro_f1"])
            logger.info("Weighted F1:          %.4f", val_metrics["weighted_f1"])
            logger.info("Training log loss:    %.4f", train_loss)
            logger.info("Validation log loss:  %.4f", val_metrics["log_loss"])
            logger.info("Validation pred time: %.2f seconds", val_metrics["inference_time"])
            logger.info("Classification Report:\n%s", val_metrics["classification_report"])

            val_summary = {
                "split": "validation",
                "accuracy": val_metrics["accuracy"],
                "macro_f1": val_metrics["macro_f1"],
                "weighted_f1": val_metrics["weighted_f1"],
                "train_log_loss": train_loss,
                "validation_log_loss": val_metrics["log_loss"],
                "inference_time_seconds": round(val_metrics["inference_time"], 4),
            }
            details.update(val_summary)
            trace.emit("metrics", **val_summary)
            summary["validation"] = val_summary

        # Save model, validation plots, validation results.txt, and validation_metrics.json
        with trace.step("save_artifacts", next_step(), total=total_steps) as details:
            saved_artifacts: list[dict[str, Any]] = []

            cm_path = evaluate.save_confusion_matrix_plot(
                cm=val_metrics["confusion_matrix"],
                classes=val_metrics["classes"],
                output_path=run_dir / "validation_confusion_matrix.png",
                title="Validation Confusion Matrix",
            )
            saved_artifacts.append({"name": "validation_confusion_matrix", "path": str(cm_path), "bytes": cm_path.stat().st_size})

            loss_plot_path = evaluate.save_loss_comparison_plot(
                losses={"Training": train_loss, "Validation": val_metrics["log_loss"]},
                output_path=run_dir / "training_validation_loss.png",
            )
            saved_artifacts.append({"name": "loss_plot", "path": str(loss_plot_path), "bytes": loss_plot_path.stat().st_size})

            model_path = run_dir / model_filename
            joblib.dump(model, model_path)
            saved_artifacts.append({"name": "model", "path": str(model_path), "bytes": model_path.stat().st_size})

            results_path = evaluate.save_results_report(
                metrics=val_metrics,
                output_path=run_dir / trainer.RESULTS_FILENAME,
                split_name="validation",
                train_loss=train_loss,
                training_time=training_time,
            )
            saved_artifacts.append({"name": "validation_results", "path": str(results_path), "bytes": results_path.stat().st_size})

            val_json_path = evaluate.save_metrics_json(
                metrics=val_metrics,
                output_path=run_dir / "validation_metrics.json",
                split_name="validation",
                run_name=run_dir.name,
                extra={"train_log_loss": train_loss, "training_time_seconds": training_time},
            )
            saved_artifacts.append({"name": "validation_metrics_json", "path": str(val_json_path), "bytes": val_json_path.stat().st_size})

            for artifact in saved_artifacts:
                trace.emit("artifact", **artifact)
            details["artifacts"] = saved_artifacts
            logger.info("Saved model to %s and validation artifacts to %s", model_path, run_dir)

        # Optional Final Step: Evaluate on held-out testing.csv
        if should_eval_test:
            with trace.step("evaluate_testing", next_step(), total=total_steps) as details:
                test_df = load_data.load_testing_data(data_dir=data_dir, include_date=False)
                X_test = test_df[load_data.TEXT_COL].astype(str)
                y_test = test_df[load_data.TARGET_COL]
                logger.info("Evaluating held-out testing split (%s records)...", f"{len(test_df):,}")

                test_metrics = evaluate.evaluate_model_on_split(
                    model=model,
                    X_texts=X_test,
                    y_true=y_test,
                    n_jobs=n_threads,
                )

                test_cm_path = evaluate.save_confusion_matrix_plot(
                    cm=test_metrics["confusion_matrix"],
                    classes=test_metrics["classes"],
                    output_path=run_dir / "testing_confusion_matrix.png",
                    title="Held-Out Testing Confusion Matrix",
                )
                test_results_path = evaluate.save_results_report(
                    metrics=test_metrics,
                    output_path=run_dir / "test_results.txt",
                    split_name="testing",
                )
                test_json_path = evaluate.save_metrics_json(
                    metrics=test_metrics,
                    output_path=run_dir / "test_metrics.json",
                    split_name="testing",
                    run_name=run_dir.name,
                )

                for name, p in [
                    ("testing_confusion_matrix", test_cm_path),
                    ("test_results", test_results_path),
                    ("test_metrics_json", test_json_path),
                ]:
                    trace.emit("artifact", name=name, path=str(p), bytes=p.stat().st_size)

                logger.info("=" * 60)
                logger.info("HELD-OUT TESTING RESULTS")
                logger.info("=" * 60)
                logger.info("Test Accuracy:       %.4f", test_metrics["accuracy"])
                logger.info("Test Macro F1:       %.4f", test_metrics["macro_f1"])
                logger.info("Test Weighted F1:    %.4f", test_metrics["weighted_f1"])
                logger.info("Test Log Loss:       %.4f", test_metrics["log_loss"])
                logger.info("Test Inference time: %.2f seconds", test_metrics["inference_time"])
                logger.info("Test Classification Report:\n%s", test_metrics["classification_report"])

                test_summary = {
                    "split": "testing",
                    "accuracy": test_metrics["accuracy"],
                    "macro_f1": test_metrics["macro_f1"],
                    "weighted_f1": test_metrics["weighted_f1"],
                    "testing_log_loss": test_metrics["log_loss"],
                    "inference_time_seconds": round(test_metrics["inference_time"], 4),
                }
                details.update(test_summary)
                trace.emit("metrics", **test_summary)
                summary["testing"] = test_summary

        total_elapsed = round(time.time() - run_start_time, 4)
        logger.info("Experiment '%s' finished successfully in %.2fs.", run_dir.name, total_elapsed)
        trace.emit(
            "run_end",
            status="ok",
            total_duration_seconds=total_elapsed,
            validation_macro_f1=val_metrics["macro_f1"],
            testing_macro_f1=summary.get("testing", {}).get("macro_f1"),
        )
        return summary
    except Exception as exc:
        total_elapsed = round(time.time() - run_start_time, 4)
        logger.exception("Experiment '%s' failed after %.2fs: %s", run_dir.name, total_elapsed, exc)
        trace.emit(
            "run_end",
            status="failed",
            total_duration_seconds=total_elapsed,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        raise
    finally:
        trace.close()
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate full CFPB complaint classification experiment (split -> load -> tfidf -> train -> evaluate)."
    )
    parser.add_argument(
        "run_dir_pos",
        nargs="?",
        default=None,
        help="Run folder name (e.g. 'run-8') or path containing config.yaml.",
    )
    parser.add_argument(
        "--run-dir",
        dest="run_dir_flag",
        default=None,
        help="Run folder name or path containing config.yaml (alternative to positional argument).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing processed CSV splits (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--raw-file",
        type=Path,
        default=DEFAULT_RAW_FILE,
        help=f"Path to raw complaints CSV used when --split-data is set (default: {DEFAULT_RAW_FILE})",
    )
    parser.add_argument(
        "--split-data",
        action="store_true",
        help="Regenerate chronological processed splits from --raw-file before training.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Do not merge exact duplicate (narrative, label) training rows before fitting.",
    )
    parser.add_argument(
        "--force-split",
        action="store_true",
        help="With --split-data, regenerate the splits even if they are already up to date.",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Run final held-out evaluation on testing.csv after training and validation.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_FILENAME,
        help=f"Model filename inside run folder (default: {DEFAULT_MODEL_FILENAME})",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=DEFAULT_TRACE_DIR,
        help=f"Directory for JSONL execution traces (default: {DEFAULT_TRACE_DIR})",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=None,
        help="Threads for the L-BFGS loss/gradient and worker processes for TF-IDF transforms "
        "(default: all CPU cores).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=trainer.DEFAULT_LOG_EVERY_ITERS,
        help=f"Log live L-BFGS progress every N iterations (default: {trainer.DEFAULT_LOG_EVERY_ITERS})",
    )
    args = parser.parse_args()
    run_dir_arg = args.run_dir_flag or args.run_dir_pos
    if not run_dir_arg:
        parser.error("Please specify a run folder containing config.yaml (e.g. 'run-8' or '--run-dir runs/run-8').")
    args.run_dir_arg = run_dir_arg
    return args


if __name__ == "__main__":
    args = parse_args()
    resolved_run_dir = trainer.resolve_run_dir(args.run_dir_arg)
    run_experiment(
        run_dir=resolved_run_dir,
        data_dir=args.data_dir,
        raw_file=args.raw_file,
        model_filename=args.model_name,
        trace_dir=args.trace_dir,
        log_every_iters=args.log_every,
        run_split_data=args.split_data,
        eval_test=args.eval_test,
        n_threads=args.n_threads,
        force_split=args.force_split,
        dedup_training_rows=not args.no_dedup,
    )
