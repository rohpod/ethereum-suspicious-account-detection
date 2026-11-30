"""Genetic Algorithm (GA) hyperparameter optimization module for Pipeline A.

Reference:
- El-Attar et al., "An Optimized Framework for Detecting Suspicious Accounts
  in the Ethereum Blockchain Network", Cryptography 2025, 9, 63.
  Section 4.3 (Classification Stage: GA Hyperparameter Optimization)
  Algorithm 2 (GA workflow for hyperparameter tuning)
  Figure 7 (GA workflow diagram)
  Tables 1, 3, 4 (GA statistics and convergence over 20 generations)
  Tables 5-7 (Hyperparameter tuning for XGBoost, SVM, and Isolation Forest)
  Table 9 (Model evaluation metrics after GA tuning)
  Section 5 (stratified 5-fold cross-validation)
  Algorithm 6 (Full Pipeline A order: clean -> z-score -> PSO -> SMOTE -> split -> GA -> models)
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import sklearn
import yaml
from deap import algorithms, base, creator, tools
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import __version__ as xgboost_version

from src.benchmark import paper_orientation_metrics
from src.evaluate import check_consistency, compute_metrics, write_results
from src.models import (
    build_isolation_forest,
    build_svm,
    build_xgboost,
    fit_predict_scores,
)
from src.pipeline_a import build_pipeline_a_data
from src.pso import hash_index

# GA settings that change only speed, never results (Phase 2.2); excluded
# from the GA cache hash so committed caches stay valid.
SPEED_ONLY_GA_KEYS = ("n_workers", "reuse_duplicates")


def resolve_n_workers(ga_cfg: dict[str, Any]) -> int:
    """Number of GA worker processes from ``ga.n_workers``.

    Missing means 1 (serial, the pre-2.2 behaviour); 0 or "auto" means one
    worker per CPU core.
    """
    import os

    value = ga_cfg.get("n_workers", 1)
    if value in (0, "auto"):
        return max(1, os.cpu_count() or 1)
    return max(1, int(value))


# Ensure DEAP creator classes are registered once safely
if "FitnessMax" not in creator.__dict__:
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if "Individual" not in creator.__dict__:
    creator.create("Individual", list, fitness=creator.FitnessMax)


def clip_individual(
    individual: list[float],
    param_specs: list[dict[str, Any]],
) -> list[float]:
    """Clip individual gene values to the parameter search space bounds.

    Args:
        individual: List of continuous gene values.
        param_specs: List of parameter specification dictionaries.

    Returns:
        The modified individual with all genes clamped within bounds.
    """
    for i, spec in enumerate(param_specs):
        low, high = spec["bounds"]
        individual[i] = float(min(max(individual[i], low), high))
    return individual


def decode_individual(
    individual: list[float],
    param_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Decode individual gene values into a dictionary of hyperparameter values.

    Handles:
    - 'int': rounded to nearest integer within [low, high].
    - 'float': continuous float within [low, high].
    - 'log10_float': decoded as 10**gene, where gene is in [low, high].

    Args:
        individual: List of continuous gene values.
        param_specs: List of parameter specification dictionaries.

    Returns:
        dict of decoded hyperparameter names and values.
    """
    params: dict[str, Any] = {}
    for val, spec in zip(individual, param_specs):
        name = spec["name"]
        ptype = spec["type"]
        low, high = spec["bounds"]
        clipped = float(min(max(val, low), high))

        if ptype == "int":
            params[name] = round(clipped)
        elif ptype == "log10_float":
            params[name] = float(10.0**clipped)
        elif ptype == "float":
            params[name] = float(clipped)
        else:
            raise ValueError(f"Unknown parameter type '{ptype}' for parameter '{name}'.")

    return params


def class_weight_ratio(y: Any) -> float:
    """Benign-to-suspicious count ratio of a label vector (XGBoost scale_pos_weight)."""
    y_arr = np.asarray(y, dtype=int)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("No suspicious (class 1) rows to weight.")
    return n_neg / n_pos


def build_tuned_model(
    model_name: str, params: dict[str, Any], cfg: dict[str, Any], weight_ratio: float | None = None
) -> Any:
    """Build a GA-tuned model; ``weight_ratio`` switches on class weighting (Phase 2.3).

    XGBoost gets ``scale_pos_weight = weight_ratio``; SVM gets
    ``class_weight="balanced"`` (sklearn computes the same ratio from the labels
    it is fitted on). Isolation Forest ignores labels, so weighting does not apply.
    """
    name = model_name.strip().lower()
    if name in {"xgboost", "xgb"}:
        extra = {"scale_pos_weight": weight_ratio} if weight_ratio is not None else {}
        return build_xgboost({**params, **extra}, cfg)
    if name in {"svm", "svc"}:
        extra = {"class_weight": "balanced"} if weight_ratio is not None else {}
        return build_svm({**params, **extra}, cfg)
    if name in {"isolation_forest", "if", "isoforest"}:
        return build_isolation_forest(params, cfg)
    raise ValueError(f"Unsupported model name '{model_name}'.")


class GAFitness:
    """Stratified K-fold cross-validated fitness evaluator on the train split only.

    Phase 2.2: the fold frames (and, with ``smote_in_fold``, the SMOTE-resampled
    training folds) are built once in ``__init__`` instead of on every
    evaluation. SMOTE output depends only on the fold and the seed, so fitness
    values are identical to building them per evaluation.
    """

    def __init__(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        param_specs: list[dict[str, Any]],
        cfg: dict[str, Any],
        record_timing: bool = False,
    ) -> None:
        self.model_name = model_name.strip().lower()
        self.param_specs = param_specs
        self.cfg = cfg
        self.eval_count = 0
        # Phase 2.1 profiling: per-evaluation timing records (None = off).
        self.timing_records: list[dict[str, Any]] | None = [] if record_timing else None

        ga_cfg = cfg.get("ga", {})
        self.cv_folds = int(ga_cfg.get("cv_folds", 3))
        self.metric = str(ga_cfg.get("metric", "accuracy")).strip().lower()
        if self.metric not in {"accuracy", "f1_suspicious"}:
            raise ValueError(
                f"Unsupported GA metric '{self.metric}'. Expected 'accuracy' or 'f1_suspicious'."
            )
        self.smote_in_fold = bool(ga_cfg.get("smote_in_fold", False))
        # Phase 2.3: "smote" (default, the paper's approach) or "class_weight"
        # (no resampling; XGBoost scale_pos_weight / SVM class_weight="balanced").
        self.imbalance = str(ga_cfg.get("imbalance", "smote")).strip().lower()
        if self.imbalance not in {"smote", "class_weight"}:
            raise ValueError(f"Unsupported ga.imbalance '{self.imbalance}'.")
        self.seed = int(cfg.get("seed", 42))

        smote_cfg = cfg.get("smote", {})
        self.k_neighbors = int(smote_cfg.get("k_neighbors", 5))

        self.X_arr = np.asarray(X_train, dtype=float)
        self.y_arr = np.asarray(y_train, dtype=int)
        self.columns = list(X_train.columns)

        skf = StratifiedKFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=self.seed,
        )
        self.splits = list(skf.split(self.X_arr, self.y_arr))

        t_smote_start = time.perf_counter()
        self.folds: list[tuple[pd.DataFrame, pd.Series, pd.DataFrame, np.ndarray]] = [
            self._build_fold(train_idx, val_idx) for train_idx, val_idx in self.splits
        ]
        # Phase 2.3: per-fold class-weight ratio (benign / suspicious) from the
        # training fold only; None when class weighting is off.
        self.fold_weight_ratio: list[float | None] = [
            class_weight_ratio(y_tr) if self.imbalance == "class_weight" else None
            for _, y_tr, _, _ in self.folds
        ]
        # One-off fold preparation (including any SMOTE), reported by profiling.
        self.setup_seconds = time.perf_counter() - t_smote_start

    def _build_fold(
        self, train_idx: np.ndarray, val_idx: np.ndarray
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, np.ndarray]:
        X_tr = pd.DataFrame(self.X_arr[train_idx], columns=self.columns)
        y_tr = pd.Series(self.y_arr[train_idx])
        X_val = pd.DataFrame(self.X_arr[val_idx], columns=self.columns)
        y_val = self.y_arr[val_idx]

        if self.smote_in_fold and self.imbalance == "smote":
            # Small-minority guard
            classes, counts = np.unique(np.asarray(y_tr, dtype=int), return_counts=True)
            if len(classes) >= 2:
                min_count = int(np.min(counts))
                if min_count >= 2:
                    k = self.k_neighbors
                    if min_count <= k:
                        k = min_count - 1
                    smote = SMOTE(k_neighbors=k, random_state=self.seed)
                    X_tr, y_tr = smote.fit_resample(X_tr, y_tr)
        return X_tr, y_tr, X_val, y_val

    def _build_model(self, params: dict[str, Any], weight_ratio: float | None = None) -> Any:
        return build_tuned_model(self.model_name, params, self.cfg, weight_ratio)

    def evaluate_params(
        self, params: dict[str, Any], with_timing: bool = False
    ) -> tuple[float, dict[str, float] | None]:
        """Mean CV fitness of decoded hyperparameters.

        Args:
            params: Decoded hyperparameters.
            with_timing: If True, also return seconds spent in fit, predict,
                score and other work, plus the total ("smote" is 0 because
                resampling happens once in ``__init__``).

        Returns:
            tuple of (mean_fitness, timing dict or None).
        """
        timing = (
            {"smote": 0.0, "fit": 0.0, "predict": 0.0, "score": 0.0, "other": 0.0}
            if with_timing
            else None
        )
        t_eval_start = time.perf_counter()

        fold_scores: list[float] = []
        for (X_tr, y_tr, X_val, y_val), ratio in zip(self.folds, self.fold_weight_ratio):
            model = self._build_model(params, ratio)
            fold_t: dict[str, float] | None = {} if timing is not None else None
            y_pred, _ = fit_predict_scores(
                self.model_name, model, X_tr, y_tr, X_val, timings=fold_t
            )
            t_score_start = time.perf_counter()

            if self.metric == "f1_suspicious":
                score = float(f1_score(y_val, y_pred, pos_label=1, zero_division=0.0))
            else:
                score = float(np.mean(y_pred == y_val))
            fold_scores.append(score)
            if timing is not None and fold_t is not None:
                timing["fit"] += fold_t["fit"]
                timing["predict"] += fold_t["predict"]
                timing["score"] += time.perf_counter() - t_score_start

        mean_score = float(np.mean(fold_scores))
        if self.metric == "f1_suspicious":
            # Roulette selection requires strictly positive fitness (> 0); floor at 1e-6 when F1 is 0
            if mean_score <= 0.0:
                mean_score = 1e-6
        elif mean_score <= 0.0:
            raise ValueError(
                f"Fitness must be positive for roulette selection; got {mean_score}."
            )

        if timing is not None:
            total = time.perf_counter() - t_eval_start
            timing["other"] = max(
                0.0, total - timing["fit"] - timing["predict"] - timing["score"]
            )
            timing["total"] = total
        return mean_score, timing

    def record(self, params: dict[str, Any], fitness: float, timing: dict[str, float] | None) -> None:
        """Count one evaluation and keep its timing record when profiling."""
        self.eval_count += 1
        if timing is not None and self.timing_records is not None:
            self.timing_records.append(
                {"eval": self.eval_count, "params": params, "fitness": fitness, **timing}
            )

    def __call__(self, individual: list[float]) -> tuple[float]:
        """Evaluate stratified cross-validation mean performance (serial path).

        Args:
            individual: List of continuous genes.

        Returns:
            tuple of (mean_fitness,).
        """
        params = decode_individual(individual, self.param_specs)
        score, timing = self.evaluate_params(params, with_timing=self.timing_records is not None)
        self.record(params, score, timing)
        return (score,)


# ---------------------------------------------------------------------------
# Phase 2.2: batch evaluation (parallel workers, duplicate reuse)
# ---------------------------------------------------------------------------

_WORKER_FITNESS: GAFitness | None = None
_WORKER_THREAD_LIMIT: Any = None


def _init_worker(fitness: GAFitness) -> None:
    """Process-pool initializer: hold the fitness object, one thread per fit.

    Each worker limits native thread pools (BLAS/OpenMP) to one thread and
    runs XGBoost with ``n_jobs=1`` so N workers use N cores, not N x cores.
    """
    global _WORKER_FITNESS, _WORKER_THREAD_LIMIT
    from threadpoolctl import threadpool_limits

    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)
    cfg = copy.deepcopy(fitness.cfg)
    cfg.setdefault("models", {}).setdefault("xgboost", {})["n_jobs"] = 1
    fitness.cfg = cfg
    _WORKER_FITNESS = fitness


def _worker_evaluate(
    params: dict[str, Any], with_timing: bool
) -> tuple[float, dict[str, float] | None]:
    assert _WORKER_FITNESS is not None, "worker not initialised"
    return _WORKER_FITNESS.evaluate_params(params, with_timing=with_timing)


class BatchEvaluator:
    """DEAP ``map`` replacement that evaluates a generation as one batch.

    - ``reuse_duplicates``: a decoded hyperparameter set evaluated earlier in
      this GA run gets its stored fitness back instead of new model fits.
      Fitness is deterministic (fixed folds and seeds), so the value is the
      same one a re-evaluation would give.
    - ``n_workers`` > 1: the remaining evaluations run in a process pool.
      Results return in input order, and evaluation draws nothing from DEAP's
      random stream, so the GA's path is unchanged.

    ``fitness.eval_count`` counts what DEAP requested (comparable with the
    paper's Table 4); ``unique_evaluations`` counts model evaluations run.
    """

    def __init__(self, fitness: GAFitness, n_workers: int = 1, reuse_duplicates: bool = True) -> None:
        self.fitness = fitness
        self.n_workers = max(1, int(n_workers))
        self.reuse_duplicates = reuse_duplicates
        self.memo: dict[str, float] = {}
        self.unique_evaluations = 0
        self.executor: Any = None

    def __enter__(self) -> Self:
        if self.n_workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            self.executor = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.fitness,),
            )
        return self

    def __exit__(self, *exc: object) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None

    def map(self, _func: Callable[..., Any], individuals: Any) -> list[tuple[float]]:
        """Evaluate ``individuals`` (DEAP calls ``toolbox.map(evaluate, invalid)``)."""
        individuals = list(individuals)
        params_list = [decode_individual(ind, self.fitness.param_specs) for ind in individuals]
        keys = [json.dumps(p, sort_keys=True) for p in params_list]

        # Which positions need a real evaluation (first occurrence of each new key).
        todo: list[int] = []
        seen: set[str] = set()
        for i, key in enumerate(keys):
            if self.reuse_duplicates and (key in self.memo or key in seen):
                continue
            todo.append(i)
            seen.add(key)

        with_timing = self.fitness.timing_records is not None
        jobs = [params_list[i] for i in todo]
        if self.executor is not None and jobs:
            outputs = list(self.executor.map(_worker_evaluate, jobs, [with_timing] * len(jobs)))
        else:
            outputs = [self.fitness.evaluate_params(p, with_timing=with_timing) for p in jobs]

        computed: dict[int, float] = {}
        for i, (score, timing) in zip(todo, outputs):
            computed[i] = score
            if self.reuse_duplicates:
                self.memo[keys[i]] = score
            if timing is not None and self.fitness.timing_records is not None:
                self.fitness.timing_records.append(
                    {"eval": len(self.fitness.timing_records) + 1, "params": params_list[i],
                     "fitness": score, **timing}
                )
        self.unique_evaluations += len(todo)
        self.fitness.eval_count += len(individuals)

        return [
            (computed[i],) if i in computed else (self.memo[keys[i]],)
            for i in range(len(individuals))
        ]


def make_ga_fitness(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_specs: list[dict[str, Any]],
    cfg: dict[str, Any],
    record_timing: bool = False,
) -> GAFitness:
    """Factory creating a GAFitness callable.

    Takes X_train, y_train and cfg arguments (no data loading inside)
    so Phase 2.0 can reuse it directly.

    Args:
        model_name: Identifier for model ('xgboost', 'svm', 'isolation_forest').
        X_train: Training feature DataFrame.
        y_train: Training label Series.
        param_specs: Parameter search space specifications.
        cfg: Configuration dictionary.
        record_timing: If True, record per-evaluation timing (Phase 2.1).

    Returns:
        GAFitness instance.
    """
    return GAFitness(model_name, X_train, y_train, param_specs, cfg, record_timing=record_timing)


def compute_ga_cache_hash(
    model_name: str,
    feature_set: str,
    ga_cfg: dict[str, Any],
    param_specs: list[dict[str, Any]],
    X_train_shape: tuple[int, int],
    y_train_shape: tuple[int, ...],
    feature_names: list[str],
    seed: int,
    library_versions: dict[str, str],
    pipeline: str = "pipeline_a",
    train_index_hash: str | None = None,
) -> str:
    """Compute deterministic SHA-256 hash for GA cache validation.

    Args:
        model_name: Identifier for model.
        feature_set: Feature set name ('pso' or 'table2').
        ga_cfg: Genetic algorithm configuration sub-dictionary.
        param_specs: Search space parameter specs.
        X_train_shape: Dimensions of training feature matrix.
        y_train_shape: Dimensions of training target vector.
        feature_names: Names of feature columns in training data.
        seed: Random seed.
        library_versions: Pinned library version mapping.
        pipeline: Pipeline identifier (default "pipeline_a").
        train_index_hash: Optional SHA-256 hash of training index.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    ga_config = copy.deepcopy(ga_cfg)
    # Phase 2.2: speed-only settings that do not change GA results.
    for speed_key in SPEED_ONLY_GA_KEYS:
        ga_config.pop(speed_key, None)
    if pipeline == "pipeline_a":
        if "smote_in_fold" in ga_config:
            del ga_config["smote_in_fold"]

    payload = {
        "model_name": model_name,
        "feature_set": feature_set,
        "ga_cfg": ga_config,
        "param_specs": param_specs,
        "X_train_shape": list(X_train_shape),
        "y_train_shape": list(y_train_shape),
        "feature_names": list(feature_names),
        "seed": seed,
        "library_versions": library_versions,
    }
    if pipeline != "pipeline_a" or train_index_hash is not None:
        payload["pipeline"] = pipeline
        payload["train_index_hash"] = train_index_hash

    dumped = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def run_ga(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict[str, Any],
    param_specs: list[dict[str, Any]] | None = None,
    feature_set: str = "pso",
    force: bool = False,
    cache_path: Path | str | None = None,
    pop_size_override: int | None = None,
    n_gen_override: int | None = None,
    verbose: bool = False,
    pipeline: str = "pipeline_a",
    train_index_hash: str | None = None,
    record_timing: bool = False,
) -> dict[str, Any]:
    """Execute Genetic Algorithm hyperparameter optimization with eaSimple semantics.

    Args:
        model_name: Identifier ('xgboost', 'svm', or 'isolation_forest').
        X_train: Training feature DataFrame (train split only).
        y_train: Training label Series (train split only).
        cfg: Configuration dictionary.
        param_specs: Search space parameter specs (defaults to cfg search_spaces).
        feature_set: Feature set identifier ('pso' or 'table2').
        force: If True, bypass cache and recompute.
        cache_path: Optional explicit cache file path.
        pop_size_override: Optional population size override (used for budget probe).
        n_gen_override: Optional generation count override (used for budget probe).
        verbose: If True, print generational progress.
        pipeline: Pipeline identifier (default "pipeline_a").
        train_index_hash: Optional SHA-256 hash of training index.
        record_timing: If True, record per-evaluation timing and return it as
            ``eval_timings`` (Phase 2.1 profiling). The cache is then neither
            read nor written, so profiling never changes committed caches.

    Returns:
        dict containing best_params, best_fitness, best_individual,
        evaluations, logbook, elapsed_seconds, and cache metadata.
    """
    t_start = time.time()
    ga_cfg = cfg.get("ga", {})
    seed = int(cfg.get("seed", 42))

    if param_specs is None:
        search_spaces = ga_cfg.get("search_spaces", {})
        if model_name not in search_spaces:
            raise KeyError(f"No search space found in config for model '{model_name}'.")
        param_specs = search_spaces[model_name]

    pop_size = pop_size_override if pop_size_override is not None else int(ga_cfg.get("population", 50))
    n_gen = n_gen_override if n_gen_override is not None else int(ga_cfg.get("generations", 20))
    cxpb = float(ga_cfg.get("cxpb", 0.5))
    mutpb = float(ga_cfg.get("mutpb", 0.2))
    indpb = float(ga_cfg.get("indpb", 0.2))
    sigma_frac = float(ga_cfg.get("sigma_fraction", 0.1))
    blend_alpha = float(ga_cfg.get("blend_alpha", 0.5))
    use_cache = (
        bool(ga_cfg.get("use_cache", True))
        and (pop_size_override is None)
        and (n_gen_override is None)
        and not record_timing
    )

    lib_versions = {
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost_version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    current_hash = compute_ga_cache_hash(
        model_name=model_name,
        feature_set=feature_set,
        ga_cfg=ga_cfg,
        param_specs=param_specs,
        X_train_shape=X_train.shape,
        y_train_shape=y_train.shape,
        feature_names=list(X_train.columns),
        seed=seed,
        library_versions=lib_versions,
        pipeline=pipeline,
        train_index_hash=train_index_hash,
    )

    results_dir = Path(cfg.get("paths", {}).get("results", "results/"))
    if cache_path is None:
        target_cache_path = results_dir / "cache" / f"ga_{pipeline}_{model_name}_{feature_set}.json"
    else:
        target_cache_path = Path(cache_path)

    # 1. Check Cache
    if use_cache and not force and target_cache_path.exists():
        with open(target_cache_path, "r", encoding="utf-8") as f:
            cache_payload = json.load(f)
        if cache_payload.get("hash") == current_hash:
            print(
                f"[GA CACHE] Reusing cached GA results for {model_name} ({feature_set}) "
                f"from {target_cache_path} (hash: {current_hash[:8]}...)"
            )
            res = cache_payload["result"]
            res["cached"] = True
            return res

    # 2. Setup Seeding and DEAP
    random.seed(seed)
    np.random.seed(seed)

    fitness_fn = make_ga_fitness(
        model_name, X_train, y_train, param_specs, cfg, record_timing=record_timing
    )
    n_workers = resolve_n_workers(ga_cfg)
    reuse_duplicates = bool(ga_cfg.get("reuse_duplicates", True))

    bounds = [spec["bounds"] for spec in param_specs]
    sigmas = [sigma_frac * (b[1] - b[0]) for b in bounds]

    def create_individual() -> Any:
        genes = [random.uniform(b[0], b[1]) for b in bounds]
        return creator.Individual(genes)

    def mate_clipped(ind1: Any, ind2: Any) -> tuple[Any, Any]:
        tools.cxBlend(ind1, ind2, alpha=blend_alpha)
        clip_individual(ind1, param_specs)
        clip_individual(ind2, param_specs)
        return ind1, ind2

    def mutate_clipped(ind: Any) -> tuple[Any]:
        tools.mutGaussian(ind, mu=0.0, sigma=sigmas, indpb=indpb)
        clip_individual(ind, param_specs)
        return (ind,)

    toolbox = base.Toolbox()
    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", mate_clipped)
    toolbox.register("mutate", mutate_clipped)
    toolbox.register("select", tools.selRoulette)
    toolbox.register("evaluate", fitness_fn)

    # 3. Setup Stats and Hall of Fame
    stats = tools.Statistics(key=lambda ind: ind.fitness.values[0])
    stats.register("avg", lambda vals: float(np.mean(vals)))
    stats.register("std", lambda vals: float(np.std(vals)))
    stats.register("min", lambda vals: float(np.min(vals)))
    stats.register("max", lambda vals: float(np.max(vals)))
    hof = tools.HallOfFame(1)

    # 4. Run eaSimple; each generation is evaluated as one batch (Phase 2.2)
    pop = toolbox.population(n=pop_size)
    with BatchEvaluator(fitness_fn, n_workers=n_workers, reuse_duplicates=reuse_duplicates) as evaluator:
        toolbox.register("map", evaluator.map)
        pop, logbook = algorithms.eaSimple(
            pop,
            toolbox,
            cxpb=cxpb,
            mutpb=mutpb,
            ngen=n_gen,
            stats=stats,
            halloffame=hof,
            verbose=verbose,
        )

    t_end = time.time()
    elapsed = t_end - t_start

    # Format logbook records
    formatted_logbook: list[dict[str, Any]] = []
    for entry in logbook:
        formatted_logbook.append({
            "gen": int(entry["gen"]),
            "nevals": int(entry["nevals"]),
            "avg": float(entry["avg"]),
            "std": float(entry["std"]),
            "min": float(entry["min"]),
            "max": float(entry["max"]),
        })

    best_ind = [float(x) for x in hof[0]]
    best_fitness = float(hof[0].fitness.values[0])
    best_params = decode_individual(best_ind, param_specs)

    result = {
        "model_name": model_name,
        "feature_set": feature_set,
        "best_params": best_params,
        "best_fitness": best_fitness,
        "best_individual": best_ind,
        "evaluations": int(fitness_fn.eval_count),
        "unique_evaluations": int(evaluator.unique_evaluations),
        "n_workers": n_workers,
        "reuse_duplicates": reuse_duplicates,
        "fold_setup_seconds": float(fitness_fn.setup_seconds),
        "logbook": formatted_logbook,
        "elapsed_seconds": elapsed,
        "seed": seed,
        "cached": False,
    }
    if fitness_fn.timing_records is not None:
        result["eval_timings"] = fitness_fn.timing_records

    # 5. Save Cache if enabled
    if use_cache and target_cache_path:
        target_cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "hash": current_hash,
            "result": result,
        }
        with open(target_cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_payload, f, indent=2)

    return result


def run_budget_probe(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict[str, Any],
    feature_set: str = "pso",
    pipeline: str = "pipeline_a",
    train_index_hash: str | None = None,
) -> dict[str, Any]:
    """Execute lightweight budget probe (population 4, 1 generation) to measure evaluation cost.

    Args:
        model_name: Identifier ('xgboost', 'svm', or 'isolation_forest').
        X_train: Training feature DataFrame.
        y_train: Training label Series.
        cfg: Configuration dictionary.
        feature_set: Feature set identifier ('pso' or 'table2').
        pipeline: Pipeline identifier (default "pipeline_a").
        train_index_hash: Optional SHA-256 hash of training index.

    Returns:
        dict containing measured seconds per eval and projections for 1000 and 600 evals.
    """
    t0 = time.time()
    probe_res = run_ga(
        model_name=model_name,
        X_train=X_train,
        y_train=y_train,
        cfg=cfg,
        feature_set=feature_set,
        force=True,
        pop_size_override=4,
        n_gen_override=1,
        verbose=False,
        pipeline=pipeline,
        train_index_hash=train_index_hash,
    )
    t1 = time.time()
    elapsed = t1 - t0
    n_evals = probe_res["evaluations"]
    sec_per_eval = elapsed / n_evals if n_evals > 0 else 0.0

    est_1000 = 1000.0 * sec_per_eval
    est_600 = 600.0 * sec_per_eval

    return {
        "model": model_name,
        "feature_set": feature_set,
        "probe_pop": 4,
        "probe_gen": 1,
        "evaluations_measured": n_evals,
        "elapsed_seconds": elapsed,
        "sec_per_eval": sec_per_eval,
        "est_1000_seconds": est_1000,
        "est_1000_minutes": est_1000 / 60.0,
        "est_600_seconds": est_600,
        "est_600_minutes": est_600 / 60.0,
        "under_30_min": est_600 < 1800.0,
    }


def find_latest_phase1_5_results(results_dir: Path | str = "results") -> dict[str, Any] | None:
    """Find and load the latest Phase 1.5 defaults results JSON."""
    dir_path = Path(results_dir)
    matches = sorted(dir_path.glob("phase1_5_pipeline_a_defaults_*.json"))
    if not matches:
        return None
    latest_file = matches[-1]
    with open(latest_file, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_ga_on_test(
    model_name: str,
    best_params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cfg: dict[str, Any],
    feature_set: str = "pso",
) -> dict[str, Any]:
    """Train the model with tuned hyperparameters on full train split and evaluate on test set.

    Compares resulting test metrics with:
    - Phase 1.5 default baseline metrics
    - Paper Table 9 GA metrics
    - Paper Tables 5-7 tuned hyperparameters

    Args:
        model_name: Identifier ('xgboost', 'svm', 'isolation_forest').
        best_params: Tuned hyperparameters from GA.
        X_train: Full train split features.
        y_train: Full train split labels.
        X_test: Test split features.
        y_test: Test split labels.
        cfg: Configuration dictionary.
        feature_set: Feature set identifier ('pso' or 'table2').

    Returns:
        dict containing metrics, default comparison, paper comparison, and consistency checks.
    """
    t_start = time.time()

    # 1. Build and fit tuned model
    norm_name = model_name.strip().lower()
    if norm_name in {"xgboost", "xgb"}:
        model = build_xgboost(best_params, cfg)
    elif norm_name in {"svm", "svc"}:
        model = build_svm(best_params, cfg)
    elif norm_name in {"isolation_forest", "if", "isoforest"}:
        model = build_isolation_forest(best_params, cfg)
    else:
        raise ValueError(f"Unsupported model name '{model_name}'.")

    y_pred, scores = fit_predict_scores(model_name, model, X_train, y_train, X_test)
    fit_predict_time = time.time() - t_start

    # 2. Compute test metrics
    metrics = compute_metrics(y_test, y_pred, scores)

    # 3. Compare with Phase 1.5 defaults
    defaults_data = find_latest_phase1_5_results()
    default_comparison: dict[str, Any] = {}
    if defaults_data and "results" in defaults_data:
        feat_results = defaults_data["results"].get(feature_set, {})
        model_defaults = feat_results.get("models", {}).get(model_name, {}).get("metrics", {})
        if model_defaults:
            default_comparison = {
                "default_metrics": {
                    "accuracy": model_defaults.get("accuracy"),
                    "precision": model_defaults.get("precision"),
                    "recall": model_defaults.get("recall"),
                    "f1": model_defaults.get("f1"),
                    "roc_auc": model_defaults.get("roc_auc"),
                    "mae": model_defaults.get("mae"),
                },
                "deltas_to_default": {
                    "accuracy": float(metrics["accuracy"] - model_defaults.get("accuracy", 0.0)),
                    "precision": float(metrics["precision"] - model_defaults.get("precision", 0.0)),
                    "recall": float(metrics["recall"] - model_defaults.get("recall", 0.0)),
                    "f1": float(metrics["f1"] - model_defaults.get("f1", 0.0)),
                    "roc_auc": float(metrics["roc_auc"] - model_defaults.get("roc_auc", 0.0)),
                    "mae": float(metrics["mae"] - model_defaults.get("mae", 0.0)),
                },
            }

    # 4. Compare with Paper Table 9 and Tables 5-7
    paper_ga_metrics = cfg.get("paper_results", {}).get("ga", {}).get(model_name, {})
    paper_ga_params = cfg.get("paper_results", {}).get("ga_params", {}).get(model_name, {})

    paper_comparison: dict[str, Any] = {
        "paper_reported_metrics": paper_ga_metrics,
        "deltas_to_paper_metrics": {
            "accuracy": float(metrics["accuracy"] - paper_ga_metrics.get("accuracy", 0.0)) if "accuracy" in paper_ga_metrics else None,
            "precision": float(metrics["precision"] - paper_ga_metrics.get("precision", 0.0)) if "precision" in paper_ga_metrics else None,
            "recall": float(metrics["recall"] - paper_ga_metrics.get("recall", 0.0)) if "recall" in paper_ga_metrics else None,
            "f1": float(metrics["f1"] - paper_ga_metrics.get("f1", 0.0)) if "f1" in paper_ga_metrics else None,
            "auc": float(metrics["roc_auc"] - paper_ga_metrics.get("auc", 0.0)) if "auc" in paper_ga_metrics else None,
            "mae": float(metrics["mae"] - paper_ga_metrics.get("mae", 0.0)) if "mae" in paper_ga_metrics else None,
        },
        "paper_reported_params": paper_ga_params,
        "our_tuned_params": best_params,
    }

    # 5. Consistency check
    expected_counts = {
        "n_test": len(y_test),
        0: int((y_test == 0).sum()),
        1: int((y_test == 1).sum()),
    }
    consistency = check_consistency({model_name: metrics}, expected_counts=expected_counts)

    return {
        "metrics": metrics,
        "fit_predict_time_seconds": fit_predict_time,
        "default_comparison": default_comparison,
        "paper_comparison": paper_comparison,
        "consistency_checks": consistency,
    }


PAPER_PARAMS_FEATURE_SETS = ("pso", "table2")
PAPER_PARAMS_MODELS = ("xgboost", "svm", "isolation_forest")


def cast_params_to_spec_types(
    model_name: str,
    params: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Cast hyperparameters to the types implied by the GA search-space specs.

    Keys whose search-space spec type is "int" (for example ``n_estimators``,
    ``max_depth``, ``max_samples``) are rounded to ``int`` so estimators that
    require integers accept values such as the paper's ``max_samples: 1000``.
    Other keys are converted to ``float``; keys absent from the specs are
    passed through unchanged.

    Args:
        model_name: Model identifier ('xgboost', 'svm', 'isolation_forest').
        params: Hyperparameters, for example the paper's Tables 5-7 values.
        cfg: Configuration dictionary providing ``ga.search_spaces``.

    Returns:
        New dict with typed hyperparameters.
    """
    specs = cfg.get("ga", {}).get("search_spaces", {}).get(model_name, [])
    types = {spec["name"]: spec["type"] for spec in specs}
    typed: dict[str, Any] = {}
    for key, value in params.items():
        ptype = types.get(key)
        if ptype == "int":
            typed[key] = round(float(value))
        elif ptype in {"float", "log10_float"}:
            typed[key] = float(value)
        else:
            typed[key] = value
    return typed


def run_paper_params(
    cfg: dict[str, Any],
    data_builder: Callable[..., dict[str, Any]] | None = None,
    feature_sets: tuple[str, ...] = PAPER_PARAMS_FEATURE_SETS,
    models: tuple[str, ...] = PAPER_PARAMS_MODELS,
) -> dict[str, Any]:
    """Evaluate the paper's published tuned hyperparameters on Pipeline A data.

    Trains XGBoost, SVM and Isolation Forest with the hyperparameters the paper
    published (Tables 5-7, ``paper_results.ga_params``) on each feature set and
    scores them on the test split, to be compared with the paper's Table 9. This
    separates differences in the pipeline from differences in our GA search.
    Data is built once per feature set. Results are written to
    ``phase1_9_paper_params_<timestamp>.json``.

    Args:
        cfg: Configuration dictionary.
        data_builder: Callable ``(cfg, feature_set=...) -> data dict`` returning
            X_train, X_test, y_train, y_test, feature_names, split_report and
            smote_report. Defaults to ``build_pipeline_a_data``; injectable for tests.
        feature_sets: Feature sets to evaluate.
        models: Models to evaluate.

    Returns:
        dict with ``out_file``, ``payload`` and ``timings``.

    Raises:
        ValueError: If a model has no ``paper_results.ga_params`` entry.
    """
    builder = data_builder if data_builder is not None else build_pipeline_a_data
    paper_params = cfg.get("paper_results", {}).get("ga_params", {})
    t_start = time.time()
    timings: dict[str, float] = {}
    results: dict[str, Any] = {}

    for fset in feature_sets:
        t_data = time.time()
        data = builder(cfg, feature_set=fset)
        timings[f"{fset}_data_prep"] = time.time() - t_data

        model_results: dict[str, Any] = {}
        for model_name in models:
            if model_name not in paper_params:
                raise ValueError(
                    f"No paper_results.ga_params entry for model '{model_name}'."
                )
            typed_params = cast_params_to_spec_types(
                model_name, paper_params[model_name], cfg
            )
            eval_res = evaluate_ga_on_test(
                model_name=model_name,
                best_params=typed_params,
                X_train=data["X_train"],
                y_train=data["y_train"],
                X_test=data["X_test"],
                y_test=data["y_test"],
                cfg=cfg,
                feature_set=fset,
            )
            timings[f"{fset}_{model_name}_fit_predict"] = eval_res["fit_predict_time_seconds"]
            model_results[model_name] = {
                "params_used": typed_params,
                "metrics": eval_res["metrics"],
                "paper_orientation": paper_orientation_metrics(eval_res["metrics"]),
                "default_comparison": eval_res["default_comparison"],
                "paper_comparison": eval_res["paper_comparison"],
                "consistency_checks": eval_res["consistency_checks"],
            }

        results[fset] = {
            "feature_count": len(data["feature_names"]),
            "features": list(data["feature_names"]),
            "smote_report": data.get("smote_report"),
            "split_report": data.get("split_report"),
            "models": model_results,
            "consistency_checks": check_consistency(
                {m: r["metrics"] for m, r in model_results.items()}
            ),
        }

    timings["total"] = time.time() - t_start
    payload = {
        "paper_params": {m: paper_params.get(m) for m in models},
        "paper_reference_table9": cfg.get("paper_results", {}).get("ga", {}),
        "results": results,
    }
    out_file = write_results("phase1_9", "paper_params", payload, cfg, timings)
    return {"out_file": out_file, "payload": payload, "timings": timings}


def write_logbook_csv(logbook: list[dict[str, Any]], out_path: Path | str) -> None:
    """Write GA logbook records to CSV matching paper Table 4 columns.

    Columns: gen, nevals, avg, std, min, max.

    Args:
        logbook: List of generation dictionary records.
        out_path: Output CSV file path.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["gen", "nevals", "avg", "std", "min", "max"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in logbook:
            writer.writerow({k: row.get(k) for k in fieldnames})


def main() -> None:
    """CLI entrypoint for Phase 1.6 GA hyperparameter tuning."""
    parser = argparse.ArgumentParser(description="Run GA hyperparameter tuning (Pipeline A).")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["xgboost", "svm", "isolation_forest"],
        help="Model to optimize with GA (required unless --paper-params is given).",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="pso",
        choices=["pso", "table2"],
        help="Feature set to extract and evaluate ('pso' or 'table2').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation of GA, bypassing any existing cache.",
    )
    parser.add_argument(
        "--budget-probe",
        action="store_true",
        help="Run lightweight probe (population 4, 1 gen) to estimate runtime.",
    )
    parser.add_argument(
        "--paper-params",
        action="store_true",
        help=(
            "Evaluate the paper's published tuned hyperparameters (Tables 5-7) "
            "on both feature sets instead of running GA."
        ),
    )
    args = parser.parse_args()
    if not args.paper_params and args.model is None:
        parser.error("--model is required unless --paper-params is given.")

    cfg_path = Path("config/config.yaml")
    if not cfg_path.exists():
        sys.exit("Error: config/config.yaml not found.")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.paper_params:
        print("Evaluating the paper's published hyperparameters (Tables 5-7)...")
        pp = run_paper_params(cfg)
        for fset, fres in pp["payload"]["results"].items():
            print(f"\n--- Feature set: {fset} ({fres['feature_count']} features) ---")
            for m_name, m_res in fres["models"].items():
                met = m_res["metrics"]
                auc = f"{met['roc_auc']:.3f}" if met["roc_auc"] is not None else "N/A"
                print(
                    f"  {m_name:17}: Acc={met['accuracy']:.4f} | F1={met['f1']:.4f} | "
                    f"Prec={met['precision']:.4f} | Rec={met['recall']:.4f} | AUC={auc}"
                )
            for chk in fres["consistency_checks"]:
                print(f"  [{'PASSED' if chk['passed'] else 'FAILED'}] {chk['name']}")
        print(f"\nSaved results JSON: {pp['out_file']}")
        return

    # 1. Prepare Pipeline A data
    print(f"Preparing Pipeline A data (feature_set={args.feature_set})...")
    data = build_pipeline_a_data(cfg, feature_set=args.feature_set)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    print(
        f"Data prepared: X_train={X_train.shape}, y_train={y_train.shape}, "
        f"X_test={X_test.shape}, y_test={y_test.shape}"
    )

    # 2. Budget Probe Mode
    if args.budget_probe:
        print(f"\n--- Running Budget Probe for {args.model} ---")
        probe_res = run_budget_probe(args.model, X_train, y_train, cfg, feature_set=args.feature_set)
        print(f"Model:                {probe_res['model']}")
        print(f"Evaluations Measured: {probe_res['evaluations_measured']} (pop={probe_res['probe_pop']}, gen={probe_res['probe_gen']})")
        print(f"Elapsed Time:         {probe_res['elapsed_seconds']:.2f}s")
        print(f"Seconds per Eval:     {probe_res['sec_per_eval']:.4f}s")
        print(f"Est. 1000 evals (50x20): {probe_res['est_1000_seconds']:.1f}s ({probe_res['est_1000_minutes']:.2f} min)")
        print(f"Est. ~600 evals (Table 4): {probe_res['est_600_seconds']:.1f}s ({probe_res['est_600_minutes']:.2f} min)")
        print(f"Under 30 minutes:     {probe_res['under_30_min']}")
        return

    # 3. Full GA Optimization
    print(f"\n--- Running Full GA for {args.model} ---")
    t0 = time.time()
    ga_res = run_ga(
        model_name=args.model,
        X_train=X_train,
        y_train=y_train,
        cfg=cfg,
        feature_set=args.feature_set,
        force=args.force,
        verbose=True,
    )
    ga_elapsed = time.time() - t0

    best_params = ga_res["best_params"]
    best_fitness = ga_res["best_fitness"]
    n_evals = ga_res["evaluations"]
    print(f"\nGA Finished! Total evaluations: {n_evals}, Best CV Accuracy: {best_fitness:.5f}")
    print(f"Best hyperparameters: {json.dumps(best_params, indent=2)}")

    # 4. Evaluate on Test Set
    print("\nEvaluating tuned model on test set...")
    eval_res = evaluate_ga_on_test(
        model_name=args.model,
        best_params=best_params,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        cfg=cfg,
        feature_set=args.feature_set,
    )

    test_metrics = eval_res["metrics"]
    print(f"Test Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall:    {test_metrics['recall']:.4f}")
    print(f"Test F1-Score:  {test_metrics['f1']:.4f}")
    print(f"Test ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix:\n{np.array(test_metrics['confusion_matrix'])}")

    # 5. Write Outputs
    timings = {
        "ga_optimization": ga_elapsed,
        "test_fit_predict": eval_res["fit_predict_time_seconds"],
    }
    out_payload: dict[str, Any] = {
        "model": args.model,
        "feature_set": args.feature_set,
        "search_space": cfg.get("ga", {}).get("search_spaces", {}).get(args.model, []),
        "best_individual": ga_res["best_individual"],
        "best_params": best_params,
        "best_fitness_cv_accuracy": best_fitness,
        "total_evaluations": n_evals,
        "logbook": ga_res["logbook"],
        "test_metrics": test_metrics,
        "default_comparison": eval_res["default_comparison"],
        "paper_comparison": eval_res["paper_comparison"],
        "consistency_checks": eval_res["consistency_checks"],
    }

    out_json_path = write_results(
        "phase1_6", f"ga_{args.model}_{args.feature_set}", out_payload, cfg, timings
    )
    print(f"Saved full results JSON: {out_json_path}")

    logbook_csv_path = out_json_path.with_name(out_json_path.stem + "_logbook.csv")
    write_logbook_csv(ga_res["logbook"], logbook_csv_path)
    print(f"Saved logbook CSV: {logbook_csv_path}")


if __name__ == "__main__":
    main()
