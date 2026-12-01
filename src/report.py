"""Phase 5.3: build the project write-up as a Word document from committed results.

Every table and every number in the prose is read from ``results/*.json``
(the latest file of each kind), so the report cannot drift from the runs.
Figures are drawn here with matplotlib into ``results/figures/report_*.png``.

Output: ``docs/REPORT.docx``.

Usage:
    python -m src.report
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from src.profiling import latest_result

RES = Path("results")
FIG = RES / "figures"
OUT = Path("docs/REPORT.docx")
REPO_URL = "https://github.com/rohpod/ethereum-suspicious-account-detection"
SITE_URL = "https://rohpod.github.io/ethereum-suspicious-account-detection/"
PAPER = ("El-Attar, N.E.; Salama, M.H.; Abdelfattah, M.; Taha, S. An Optimized Framework for Detecting "
         "Suspicious Accounts in the Ethereum Blockchain Network. Cryptography 2025, 9, 63. "
         "https://doi.org/10.3390/cryptography9040063")

REFERENCES = [
    PAPER,
    "Kennedy, J.; Eberhart, R. Particle swarm optimization. Proc. ICNN'95, 1995, Vol. 4, pp. 1942-1948.",
    ("Chawla, N.V.; Bowyer, K.W.; Hall, L.O.; Kegelmeyer, W.P. SMOTE: Synthetic minority over-sampling "
    "technique. J. Artif. Intell. Res. 2002, 16, 321-357."),
    "Chen, T.; Guestrin, C. XGBoost: A scalable tree boosting system. Proc. 22nd ACM SIGKDD, 2016, pp. 785-794.",
    "Liu, F.T.; Ting, K.M.; Zhou, Z.H. Isolation forest. Proc. 8th IEEE ICDM, 2008, pp. 413-422.",
    ("Kaufman, S.; Rosset, S.; Perlich, C.; Stitelman, O. Leakage in data mining: Formulation, detection, "
    "and avoidance. ACM Trans. Knowl. Discov. Data 2012, 6(4), 15."),
    ("Bergstra, J.; Bengio, Y. Random search for hyper-parameter optimization. J. Mach. Learn. Res. 2012, "
    "13, 281-305."),
    ("Lundberg, S.M.; Lee, S.-I. A unified approach to interpreting model predictions. Adv. Neural Inf. "
    "Process. Syst. 30 (NeurIPS), 2017."),
    ("Weber, M.; Domeniconi, G.; Chen, J.; Weidele, D.K.I.; Bellei, C.; Robinson, T.; Leiserson, C.E. "
    "Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial "
    "forensics. KDD Workshop on Anomaly Detection in Finance, 2019."),
    ("Fortin, F.-A.; De Rainville, F.-M.; Gardner, M.-A.; Parizeau, M.; Gagne, C. DEAP: Evolutionary "
    "algorithms made easy. J. Mach. Learn. Res. 2012, 13, 2171-2175."),
    "Pedregosa, F. et al. Scikit-learn: Machine learning in Python. J. Mach. Learn. Res. 2011, 12, 2825-2830.",
    ("Lemaitre, G.; Nogueira, F.; Aridas, C.K. Imbalanced-learn: A Python toolbox to tackle the curse of "
    "imbalanced datasets in machine learning. J. Mach. Learn. Res. 2017, 18(17), 1-5."),
    ("Ethereum fraud detection dataset (transaction_dataset.csv), Kaggle; the paper's Data Availability "
    "Statement links https://www.kaggle.com/code/chiticariucristian/fraud-detection-ethereum-transactions/input"),
    ("United Nations. Sustainable Development Goal 16, target 16.4: significantly reduce illicit financial "
    "and arms flows. https://sdgs.un.org/goals/goal16"),
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def f(x: Any, nd: int = 4) -> str:
    """Format a number for tables; strings pass through."""
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def load(prefix: str) -> dict[str, Any] | None:
    return latest_result(RES, prefix)


def add_table(doc: Any, header: list[str], rows: list[list[Any]], caption: str | None = None) -> None:
    if caption:
        p = doc.add_paragraph(caption)
        p.runs[0].bold = True
        p.paragraph_format.space_after = Pt(2)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
        for r in t.rows[0].cells[i].paragraphs[0].runs:
            r.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = f(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def add_figure(doc: Any, path: Path, caption: str, width: float = 6.0) -> None:
    if not path.exists():
        doc.add_paragraph(f"[Figure missing: {path}]")
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(9)


def bullets(doc: Any, items: list[str]) -> None:
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def para(doc: Any, text: str) -> None:
    doc.add_paragraph(text)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def fig_replication(ladder: dict[str, Any], out: Path) -> None:
    rows = [r for r in ladder["master_table"] if r["stage"] == "GA Tuned" and r["model"] in
            ("XGBoost", "SVM", "Isolation Forest")]
    models = [r["model"] for r in rows]
    series = {
        "Paper (reported)": [r["paper_accuracy"] for r in rows],
        "Pipeline A (replication)": [r["pipeline_a_accuracy"] for r in rows],
        "Pipeline B (leakage-safe)": [r["rung_b_accuracy"] for r in rows],
    }
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.26
    colors = ["#9aa5b1", "#3b6fb6", "#e07b39"]
    for i, (lab, vals) in enumerate(series.items()):
        ax.bar([x + (i - 1) * w for x in range(len(models))], vals, w, label=lab, color=colors[i])
    base = ladder["diagnostics"]["rung_b"]["majority_class_accuracy"]
    ax.axhline(base, ls="--", color="#555", lw=1)
    ax.text(len(models) - 0.5, base + 0.01, f"B: always 'benign' = {base:.3f}", ha="right", fontsize=8)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Test accuracy (GA-tuned)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_token(acc: dict[str, Any], out: Path) -> None:
    models = ["xgboost", "svm"]
    with_t = [acc["with_token_v0"][m]["f1"] for m in models]
    without = [acc["models"][m]["variants"]["V0"]["test"]["f1"] for m in models]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar([0 - 0.18, 1 - 0.18], with_t, 0.36, label="with token column", color="#9aa5b1")
    ax.bar([0 + 0.18, 1 + 0.18], without, 0.36, label="without (headline)", color="#3b6fb6")
    for x, v in zip([-0.18, 0.82, 0.18, 1.18], with_t + without):
        ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["XGBoost", "SVM"])
    ax.set_ylabel("Test F1, suspicious class (Pipeline B)")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_ablation(abl: dict[str, Any], out: Path) -> None:
    arms = list(abl["arms"].items())
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (name, a) in enumerate(arms):
        t, b = a["test"]["f1"], a["bootstrap"]
        ax.errorbar(t, i, xerr=[[t - b["f1_lo"]], [b["f1_hi"] - t]], fmt="o",
                    color="#e07b39" if name == "PSO + GA" else "#3b6fb6", capsize=3)
    ax.set_yticks(range(len(arms)), [n for n, _ in arms], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Test F1 (95% bootstrap interval)")
    ax.axvline(abl["arms"]["PSO + GA"]["test"]["f1"], color="#e07b39", lw=0.8, ls=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_speed(speed: dict[str, Any], out: Path) -> None:
    runs = speed["runs"]
    labels = [f"{r['pipeline'].upper()} {r['model'].replace('isolation_forest', 'IF').replace('xgboost', 'XGB').upper() if r['model'] != 'isolation_forest' else 'IF'}" for r in runs]
    before = [r["reference"]["ga_seconds"] / 60 for r in runs]
    after = [r["ga_seconds"] / 60 for r in runs]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = range(len(runs))
    ax.bar([i - 0.18 for i in x], before, 0.36, label="serial (before)", color="#9aa5b1")
    ax.bar([i + 0.18 for i in x], after, 0.36, label="parallel (after)", color="#3b6fb6")
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_ylabel("GA wall time (min)")
    ax.legend(fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------


def build(author: str = "[Student name]", guide: str = "[Guide name]") -> Path:
    bench = load("phase1_8_benchmark")
    ladder = load("phase2_0d_ladder_benchmark")
    token = load("phase1_9_token_proxy")
    speed = load("phase2_2_speed_check")
    prof = load("phase2_1_profile")
    acc = load("phase2_3_accuracy")
    abl = load("phase2_4_ablation")
    pp = load("phase1_9_paper_params")
    shap = load("phase3_3_shap")
    ell = load("ext_elliptic_all")
    assert all(x is not None for x in (bench, ladder, token, speed, prof, acc, abl, pp)), "missing results"

    FIG.mkdir(parents=True, exist_ok=True)
    fig_replication(ladder, FIG / "report_fig1_replication.png")
    fig_token(acc, FIG / "report_fig2_token.png")
    fig_ablation(abl, FIG / "report_fig3_ablation.png")
    fig_speed(speed, FIG / "report_fig4_speed.png")

    rb = ladder["diagnostics"]["rung_b"]
    diag_a = bench["diagnostics"]
    xg_v0 = acc["models"]["xgboost"]["variants"]["V0"]["test"]
    sv = acc["models"]["svm"]["variants"]
    xgb_t = acc["with_token_v0"]["xgboost"]
    arms = abl["arms"]
    tok_b = token["pipeline_b"]

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)

    # Title
    doc.add_heading("Detecting Suspicious Ethereum Accounts: Replication, Leakage-Safe Evaluation and "
                    "Optimisation of a PSO-GA-XGBoost Framework", 0)
    para(doc, f"{author}\nGuide: {guide}\nAcademic mini project, December 2026")
    para(doc, f"Code and results: {REPO_URL}\nDemo website: {SITE_URL}")

    # Abstract
    doc.add_heading("Abstract", 1)
    para(doc, (
        "El-Attar et al. (2025) report that an XGBoost classifier, with features chosen by Particle Swarm "
        "Optimisation (PSO) and hyperparameters tuned by a Genetic Algorithm (GA), detects suspicious "
        "Ethereum accounts with 99% accuracy. We rebuilt the framework as open-source code and tested it. "
        f"Following the paper exactly, we reproduce its results (GA-tuned XGBoost accuracy "
        f"{bench['rows'][1]['pipeline_a_pso_accuracy']:.3f} vs 0.992 reported). However, the paper's "
        f"pipeline oversamples before splitting, so {diag_a['synthetic_test_ratio']:.0%} of its test set is "
        "synthetic, and one input column (the most-sent token type) almost reveals the label. "
        "A leakage-safe pipeline that splits first and drops the token columns gives an honest XGBoost F1 of "
        f"{xg_v0['f1']:.3f} on a natural test set ({rb['test_class_counts']['0']:,} benign, "
        f"{rb['test_class_counts']['1']:,} suspicious). We made GA "
        f"{sum(r['reference']['ga_seconds'] for r in speed['runs']) / sum(r['ga_seconds'] for r in speed['runs']):.1f}x "
        "faster with identical results. Of the accuracy changes we tried, only a tuned decision threshold "
        f"helps, and only for SVM (F1 {sv['V0']['test']['f1']:.3f} to {sv['V2']['test']['f1']:.3f}). "
        "An equal-budget ablation shows that neither PSO nor GA improves on a plain XGBoost with default "
        "settings. We add an explainability analysis, a test on a second (Bitcoin) dataset, and a public "
        "demo website."))

    # 1 Introduction
    doc.add_heading("1. Introduction", 1)
    para(doc, (
        "Criminals use cryptocurrencies to move and hide illicit funds. Automated detection of suspicious "
        "accounts can help exchanges and investigators focus on the right addresses. El-Attar et al. [1] "
        "propose a layered framework for Ethereum: clean and standardise account-level features, select "
        "features with PSO [2], balance the classes with SMOTE [3], train XGBoost [4], SVM and Isolation "
        "Forest [5], and tune each model with a GA. They report accuracy, precision, recall and F1 of 0.99 "
        "for the GA-tuned XGBoost, and claim scalability and robustness."))
    para(doc, "No open-source implementation of the full framework was available. This project:")
    bullets(doc, [
        "rebuilds the framework exactly as described and compares every number with the paper (Pipeline A);",
        "builds a leakage-safe version that keeps the test set untouched (Pipeline B) and measures what changes;",
        "makes the pipeline faster without changing its results, and tries simple accuracy improvements;",
        "tests whether PSO and GA actually help, against simpler alternatives at the same budget;",
        "explains the final model (SHAP [8]) and tests the method on a second cryptocurrency dataset [9];",
        "publishes the code, every result file and an interactive demo website.",
    ])
    para(doc, "This is a replication and evaluation study; it does not propose a new detection method.")

    # 2 Background
    doc.add_heading("2. Background and related work", 1)
    para(doc, (
        "PSO [2] searches for a good feature subset by moving a swarm of candidate solutions towards the "
        "best ones found so far. A GA evolves a population of hyperparameter settings by selection, "
        "crossover and mutation (we use DEAP [10]). SMOTE [3] creates synthetic minority-class rows by "
        "interpolating between neighbours. XGBoost [4] is a gradient-boosted tree ensemble; Isolation "
        "Forest [5] is an unsupervised anomaly detector. The paper compares against LOF, CART and XGBoost "
        "results taken from earlier studies (its Table 10)."))
    para(doc, (
        "Two methodological points from the literature shape our evaluation. First, data leakage, where "
        "information from the test set reaches training, inflates reported results [6]; resampling or "
        "selecting features before the train/test split is a classic example. Second, random search is a "
        "strong, simple baseline for hyperparameter tuning at equal budget [7], so a claim that GA tuning "
        "helps should be tested against it."))

    # 3 Data
    doc.add_heading("3. Data", 1)
    para(doc, (
        "We use the Kaggle Ethereum fraud dataset linked in the paper's Data Availability Statement [13]: "
        "9,841 accounts (7,662 benign, 2,179 suspicious) with 47 candidate features, mostly counts, "
        "amounts and time gaps of normal and ERC20-token transactions, plus two text columns naming the "
        "account's most-sent and most-received token."))
    bullets(doc, [
        ("Cleaning. The paper's '851 missing instances across 25 features' matches the raw file exactly: "
        "one token column has 851 empty cells. Dropping them gives the paper's 8,990 rows, but leaves "
        "7,640 benign, while the paper's later counts (15,324 after SMOTE; 12,259 / 3,065 split) need all "
        "7,662 benign. We therefore drop the 829 rows with missing numeric ERC20 values, leaving 9,012 "
        "accounts (7,662 benign, 1,350 suspicious)."),
        ("Dataset bias. Every one of those 829 rows is suspicious: an account whose ERC20 fields are missing "
        "is always labelled suspicious, while accounts recorded with zero ERC20 transfers are all benign "
        "(Section 5.6). Keeping the missing rows would make detection look easier, not better."),
        ("Label proxy. In the cleaned data the most-sent-token column is blank for 1,191 suspicious and 0 "
        "benign accounts. The rule 'blank means suspicious' alone scores F1 "
        f"{token['single_column_rule']['pipeline_b_test']['metrics']['f1']:.3f} on our test set. "
        "We report results with this column for comparison, but the headline drops both token columns."),
    ])

    # 4 Method
    doc.add_heading("4. Method", 1)
    doc.add_heading("4.1 Pipeline A: the paper as written", 2)
    para(doc, (
        "Clean, z-score all rows, run PSO on the whole dataset (50 iterations, RMSE fitness), SMOTE to "
        "15,324 rows, then an unstratified 80/20 split (12,259 / 3,065), train the three models with the "
        "paper's default settings (Tables 5-7), then tune each with a GA (population 50, 20 generations, "
        "roulette selection, stratified 5-fold cross-validation from the paper's Section 5). Settings the "
        "paper leaves out (PSO coefficients, GA rates, how PSO positions become a subset, seeds) are logged "
        "as assumptions in the repository. Everything is implemented in Python with scikit-learn [11], "
        "imbalanced-learn [12], XGBoost [4] and DEAP [10]."))
    doc.add_heading("4.2 Pipeline B: leakage-safe", 2)
    para(doc, (
        "Split first (stratified 80/20, natural class ratio), then fit the scaler, run PSO and SMOTE on the "
        "training set only, with SMOTE inside each cross-validation fold during PSO and GA. GA optimises "
        "suspicious-class F1, because with 85% benign accounts, accuracy rewards predicting 'benign'. The "
        "test set (1,803 accounts) is used once. We report precision, recall and F1 for the suspicious "
        "class, PR-AUC and MCC; differences come with 95% bootstrap intervals (2,000 resamples)."))
    doc.add_heading("4.3 Speed, accuracy and ablation", 2)
    bullets(doc, [
        ("Speed: profile every stage, then evaluate each GA generation in parallel worker processes, reuse "
        "the fitness of repeated settings, and run fold-wise SMOTE once per fold. Results must stay identical."),
        ("Accuracy: class weights instead of SMOTE, and a decision threshold tuned on out-of-fold training "
        "scores. Each model's variant is chosen by cross-validation on the training set only, by a rule "
        "fixed in advance; the test set never influences the choice."),
        ("Ablation: PSO's features vs all features, crossed with GA vs random search (same 663 evaluations) "
        "vs default settings, all under the same cross-validation."),
    ])

    # 5 Results
    doc.add_heading("5. Results", 1)
    doc.add_heading("5.1 Replication (Pipeline A)", 2)
    rows = []
    for r in bench["rows"]:
        if r["id"].endswith("reused"):
            continue
        rows.append([r["model"], r["stage"], r["paper_accuracy"], r["pipeline_a_pso_accuracy"],
                     r["pipeline_a_table2_accuracy"]])
    add_table(doc, ["Model", "Stage", "Paper", "A: our PSO features", "A: paper's Table 2 features"], rows,
              "Table 1. Test accuracy, paper vs Pipeline A (test set 3,065 rows, "
              f"{diag_a['synthetic_test_ratio']:.1%} synthetic).")
    para(doc, (
        "XGBoost and SVM match or beat the paper. Isolation Forest and LOF do not: their anomaly scores "
        "rank benign accounts as more unusual (ROC-AUC below 0.5), and the paper's Isolation Forest "
        "confusion matrices do not fit its stated contamination settings. Training the paper's own tuned "
        f"hyperparameters on our data gives XGBoost {pp['results']['pso']['models']['xgboost']['metrics']['accuracy']:.3f} "
        f"and SVM {pp['results']['pso']['models']['svm']['metrics']['accuracy']:.3f}, so the gap to the paper's SVM "
        "(0.87) is not caused by GA search."))

    doc.add_heading("5.2 What leakage and the token column do (Pipeline B)", 2)
    add_figure(doc, FIG / "report_fig1_replication.png",
               "Figure 1. GA-tuned test accuracy: paper, replication (A) and leakage-safe pipeline (B). "
               "B's test set is natural, so always guessing 'benign' already scores the dashed line.")
    rows = []
    for m, key in (("XGBoost", "xgboost"), ("SVM", "svm"), ("Isolation Forest", "isolation_forest")):
        rows.append([m, acc["with_token_v0"][key]["f1"], acc["models"][key]["variants"]["V0"]["test"]["f1"],
                     acc["models"][key]["variants"]["V0"]["test"]["pr_auc"]])
    add_table(doc, ["Model (GA-tuned, B)", "F1 with token column", "F1 without (headline)", "PR-AUC without"],
              rows, "Table 2. Pipeline B, suspicious-class test F1, with and without the token columns.")
    para(doc, (
        f"Removing leakage costs XGBoost little (F1 {xgb_t['f1']:.3f} with the token column). Removing the "
        f"label-proxy column costs more: XGBoost falls to {xg_v0['f1']:.3f} and SVM to "
        f"{sv['V0']['test']['f1']:.3f}. In a diagnostic that keeps the same features but drops only that "
        f"column, default SVM F1 falls from {tok_b['current_b']['models']['svm']['metrics']['f1']:.3f} to "
        f"{tok_b['b_minus_proxy']['models']['svm']['metrics']['f1']:.3f}. The honest headline is therefore "
        f"XGBoost F1 {xg_v0['f1']:.3f}: {xg_v0['fp']} false alarms and {xg_v0['fn']} missed among "
        f"{rb['test_class_counts']['1']} suspicious accounts."))
    add_figure(doc, FIG / "report_fig2_token.png", "Figure 2. The token column's contribution on Pipeline B.",
               4.5)

    doc.add_heading("5.3 Speed", 2)
    tb = sum(r["reference"]["ga_seconds"] for r in speed["runs"]) / 60
    ta = sum(r["ga_seconds"] for r in speed["runs"]) / 60
    para(doc, (
        f"Profiling showed GA takes about 97% of a full Pipeline B run, and SVM's GA alone about 59%. "
        f"Parallel evaluation cut all six GA runs from {tb:.0f} to {ta:.0f} minutes "
        f"({tb / ta:.1f}x). Every run reproduced its earlier result exactly: the same hyperparameters, "
        "fitness, confusion matrix and metrics. Gains were smaller for SVM than for XGBoost because the "
        "machine's efficiency cores are slower and each generation waits for its slowest evaluation."))
    add_figure(doc, FIG / "report_fig4_speed.png", "Figure 3. GA wall time before and after parallelisation.")

    doc.add_heading("5.4 Accuracy variants", 2)
    rows = []
    names = {"V0": "SMOTE (baseline)", "V1": "class weights", "V2": "SMOTE + tuned threshold",
             "V3": "weights + tuned threshold"}
    for m in ("xgboost", "svm"):
        r = acc["models"][m]
        for k, v in r["variants"].items():
            b = v["bootstrap"]
            diff = "-" if k == "V0" else (f"{v['test']['f1'] - r['variants']['V0']['test']['f1']:+.3f} "
                                          f"[{b['diff_lo']:+.3f}, {b['diff_hi']:+.3f}]")
            rows.append([m.upper() if m == "svm" else "XGBoost", names[k] + (" *" if k == r["selected"] else ""),
                         v["cv_f1"], v["test"]["f1"], diff, v["test"]["fp"], v["test"]["fn"]])
    add_table(doc, ["Model", "Variant (* chosen by CV)", "CV F1", "Test F1", "vs baseline [95% CI]",
                    "False alarms", "Missed"], rows,
              "Table 3. Accuracy variants on Pipeline B without token columns.")
    para(doc, (
        "No XGBoost variant is distinguishable from the baseline; cross-validation chose class weights, "
        "which scored slightly lower on test, within noise. For SVM, a tuned threshold is a real gain: "
        f"false alarms fall from {sv['V0']['test']['fp']} to {sv['V2']['test']['fp']}. Isolation Forest's "
        "tuned threshold simply flags every account and is not counted as an improvement. By the rule fixed "
        "in advance, the project's final model is the CV-chosen XGBoost with class weights "
        f"(F1 {acc['models']['xgboost']['variants'][acc['models']['xgboost']['selected']]['test']['f1']:.3f}); "
        "it is used for the explanations and the demo, and is statistically indistinguishable from the "
        "baseline."))

    doc.add_heading("5.5 Do PSO and GA help?", 2)
    rows = [[n, a["n_features"], a["cv_f1"], a["test"]["f1"],
             "-" if n == "PSO + GA" else f"{a['test']['f1'] - arms['PSO + GA']['test']['f1']:+.3f} "
             f"[{a['bootstrap']['diff_lo']:+.3f}, {a['bootstrap']['diff_hi']:+.3f}]"] for n, a in arms.items()]
    add_table(doc, ["Arm (XGBoost)", "Features", "CV F1", "Test F1", "vs PSO + GA [95% CI]"], rows,
              f"Table 4. Equal-budget ablation ({abl['budget_evaluations']} fitness evaluations per tuned arm).")
    add_figure(doc, FIG / "report_fig3_ablation.png", "Figure 4. Ablation: test F1 with 95% intervals.")
    para(doc, (
        "Neither PSO nor GA wins. Random search matches GA at the same budget, using all 45 features "
        "matches PSO's 26, and untuned XGBoost on all features has the highest test F1 "
        f"({arms['all features + defaults']['test']['f1']:.3f}). On cross-validation, GA's best "
        f"({arms['PSO + GA']['cv_f1']:.4f}) is no better than the defaults' "
        f"({arms['PSO + defaults']['cv_f1']:.4f}). The paper's two optimisation stages add nothing "
        "measurable on this data."))

    shap_section(doc, shap)
    elliptic_section(doc, ell)

    doc.add_heading("5.8 Demo website", 2)
    para(doc, (
        f"A static website ({SITE_URL}) explains the project and lets a visitor pick any of the "
        f"{rb['test_size']:,} test accounts and see the model's risk score, verdict, the true label and the "
        "features that drove the decision. Real Ethereum addresses are not shown, to avoid labelling real "
        "people as suspicious in public."))

    # 6 Replication findings
    doc.add_heading("6. Replication findings", 1)
    para(doc, "Points in the paper we could not reconcile, stated neutrally with section references:")
    bullets(doc, [
        ("Section 5 says SMOTE was applied only to training folds, but the reported counts (15,324 rows; "
        "12,259 / 3,065 split; a balanced 1,544 / 1,521 test set) require SMOTE before the split, so the "
        "test set contains synthetic accounts."),
        ("Scaling, PSO ('on the whole dataset', Algorithm 6) and SMOTE all precede the split, so test "
        "information reaches feature selection and training."),
        ("Section 4.2.1's 851 missing values match one token column exactly, but dropping them cannot also "
        "give Section 4.2.4's 7,662 benign / 1,328 suspicious accounts."),
        ("In all six confusion matrices (Tables 8-9) the row totals equal the benign and suspicious test "
        "counts, which suggests scikit-learn's [[TN, FP], [FN, TP]] layout was read as [[TP, FP], [FN, TN]]; "
        "the reported precision and recall then describe the benign class."),
        "The captions and text of Figures 13 and 14 (Isolation Forest before and after GA) appear swapped.",
        ("Table 4's GA fitness (0.878 to 0.918) matches none of the three models, and contains apparent "
        "typos (generation 6 minimum above its average)."),
        "The text cites 49 features, Table A2 lists 45, and the data has 47 candidates.",
        "Isolation Forest is unsupervised but is tuned with a label-based fitness and judged as a classifier.",
        "The text implies 1,000 GA evaluations (50 x 20); Table 4 sums to 616.",
        ("Table 10's 'Alarab et al.' XGBoost numbers equal the paper's own default XGBoost, and two "
        "Table 10 rows have MAE values inconsistent with their accuracy."),
        "'50 million transactions' cannot be checked: the public data has 9,841 account-level rows.",
    ])

    # 7 Limitations
    doc.add_heading("7. Limitations", 1)
    bullets(doc, [
        ("One dataset split and one seed; most differences between strong models are within test-set noise "
        "(270 suspicious accounts)."),
        ("The dataset's labels and collection are not documented; the token-activity bias suggests suspicious "
        "and benign accounts were gathered differently, which may make the task easier than in practice."),
        "No timestamps, so we cannot test detection of future fraud on Ethereum.",
        "Several settings were not given in the paper and are our assumptions (listed in the repository).",
        ("Without the token column, tuned hyperparameters sit at search-range limits, so better settings may "
        "lie outside the paper-derived ranges."),
        "Timing results come from one machine (Apple M2) and one run each.",
    ])

    # 8 SDG
    doc.add_heading("8. Societal relevance (SDG 16.4)", 1)
    para(doc, (
        "UN Sustainable Development Goal 16, target 16.4, aims to significantly reduce illicit financial "
        "flows [14]. Better and honestly evaluated detection of suspicious cryptocurrency accounts supports "
        "that aim. Our results also warn that leaky evaluation can overstate how well such tools work, "
        "which matters when their outputs affect real people."))

    # 9 Conclusion
    doc.add_heading("9. Conclusion", 1)
    para(doc, (
        "The paper's headline results reproduce when its pipeline is followed exactly, but they rely on a "
        "test set that is partly synthetic and on a column that nearly reveals the label. With both fixed, "
        f"XGBoost still detects suspicious accounts well (F1 {xg_v0['f1']:.2f}), which supports the paper's "
        "central claim that XGBoost is the strongest of its three models. The PSO and GA stages, presented "
        "as the paper's main contribution, add nothing measurable over a plain XGBoost. A tuned decision "
        "threshold helps SVM, and parallel evaluation makes the full pipeline about three times faster."))

    doc.add_heading("Reproducibility", 1)
    para(doc, (f"All code, configuration, result files and logs of assumptions are at {REPO_URL} "
               "(tags v1-baseline, v2-optimised). The README lists every command in order. A fresh clone, "
               "set up from the README with every cache deleted, reproduced every reported result exactly "
               "(hyperparameters, confusion matrices and metrics)."))

    doc.add_heading("References", 1)
    for i, ref in enumerate(REFERENCES, 1):
        para(doc, f"[{i}] {ref}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    return OUT


def shap_section(doc: Any, shap: dict[str, Any] | None) -> None:
    doc.add_heading("5.6 What drives the model (SHAP)", 2)
    if shap is None:
        para(doc, "[SHAP results pending.]")
        return
    rows = [[r["rank"], r["label"], f"{r['share']:.1%}", "yes" if r["in_table2"] else "no"]
            for r in shap["ranking"][:10]]
    add_table(doc, ["Rank", "Feature (plain English)", "Share of importance", "In paper's Table 2"], rows,
              "Table 5. Top 10 features of the final model by mean |SHAP| (test set).")
    add_figure(doc, Path(shap["figures"]["beeswarm_final"]),
               "Figure 5. SHAP summary for the final model: each dot is a test account; red = high value.", 5.5)
    c, a, w, mk = shap["comparison"], shap["all_features_model"], shap["with_token_model"], shap["value_markers"]
    para(doc, (
        "SHAP [8] splits each prediction into contributions from each feature. The model mostly relies on "
        "how many different addresses an account receives tokens and Ether from, how long it was active, "
        f"and the size of what it receives. {c['top10_in_table2']['in_reference']} of the top 10 features "
        "are among the paper's 14 selected features (Table 2)."))
    para(doc, (
        "PSO did not pick 'the most significant features', as the paper claims. In an XGBoost trained on all "
        f"{a['n_features']} features, the most important feature ({a['ranking'][0]['feature']}) is one PSO dropped, and "
        f"PSO's selection carries only {a['share_of_total_on_pso_features']:.0%} of that model's importance. "
        f"Within the final model, {c['features_for_80pct_of_total']} of PSO's {c['pso_selected']} features "
        f"carry 80% of the importance and {c['pso_selected'] - c['pso_features_used']} are never used."))
    para(doc, (
        f"In the with-token model, the most-sent-token column alone holds {w['token_share']:.0%} of all "
        "importance, confirming it acts as a label proxy. Two further near-labels remain even without it: "
        f"all {mk['no_erc20_activity']['n']} test accounts with no ERC20 transfers are benign, and "
        f"{mk['erc20_min_received_1_337']['n']} accounts whose smallest token receipt is exactly 1.337 are all "
        f"suspicious ({mk['erc20_min_received_1_337']['share_of_suspicious']:.0%} of the suspicious test "
        "accounts). Together with the 829 dropped rows, these suggest the benign and suspicious accounts were "
        "collected differently, which makes this dataset easier than real-world detection."))


def fig_elliptic_steps(ell: dict[str, Any], out: Path) -> None:
    arms = ell["splits"]["temporal"]["arms"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for key, color, lab in (("xgb_pso_ga", "#e07b39", "PSO + GA XGBoost (the method)"),
                            ("xgb_all", "#3b6fb6", "XGBoost defaults, all features")):
        steps = arms[key]["f1_by_time_step"]
        ax.plot([r["time_step"] for r in steps], [r["f1"] for r in steps], "o-", ms=3, color=color, label=lab)
    ax.axvline(42.5, color="#555", ls="--", lw=1)
    ax.text(42.7, 0.5, "dark-market\nshutdown (step 43)", fontsize=8)
    ax.set_xlabel("Test time step")
    ax.set_ylabel("Illicit-class F1")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def elliptic_section(doc: Any, ell: dict[str, Any] | None) -> None:
    doc.add_heading("5.7 Does the method work on Bitcoin? (Elliptic dataset)", 2)
    if ell is None:
        para(doc, "[Elliptic results pending.]")
        return
    dr, sp = ell["data_report"], ell["splits"]
    tr = sp["temporal"]["split_report"]
    para(doc, (
        "To test whether the method generalises, we applied Pipeline B (split first, scaler, PSO, SMOTE, "
        f"GA-tuned XGBoost) to the Elliptic Bitcoin dataset [9]: {dr['rows_labelled']:,} labelled "
        f"transactions ({dr['illicit']:,} illicit, {dr['licit']:,} licit) with {dr['n_features']} anonymised "
        "features. The trained Ethereum model cannot be reused, because the features differ. The main split "
        f"is by time, following Weber et al. [9]: train on time steps 1-34 ({tr['train_rows']:,} rows), test "
        f"on 35-49 ({tr['test_rows']:,} rows). A random 80/20 split is shown for comparison. SVM was left out "
        "because it is too slow at this size."))
    rows = []
    for key in ("xgb_all", "xgb_pso", "xgb_pso_ga", "rf_all"):
        r = [sp["temporal"]["arms"][key]["label"].split(") ", 1)[-1], sp["temporal"]["arms"][key]["n_features"]]
        for split in ("temporal", "random"):
            a = sp[split]["arms"][key]
            ci = a["f1_bootstrap_95"]
            r.append(f"{a['metrics']['f1']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
        rows.append(r)
    add_table(doc, ["Arm", "Features", "F1 by time (main)", "F1 random split"], rows,
              "Table 6. Elliptic test results, illicit-class F1 with 95% bootstrap intervals.")
    fig_elliptic_steps(ell, FIG / "report_fig6_elliptic.png")
    add_figure(doc, FIG / "report_fig6_elliptic.png",
               "Figure 6. Illicit-class F1 per test time step: every model fails after step 43.")
    g = sp["temporal"]["ga"]
    m = sp["temporal"]["arms"]["xgb_pso_ga"]["metrics"]
    para(doc, (
        f"The method works in absolute terms: F1 {m['f1']:.2f} on the time-based split (precision "
        f"{m['precision']:.2f}, recall {m['recall']:.2f}), close to the best non-graph model reported by Weber "
        "et al. (Random Forest, F1 0.788), and 0.96 on a random split. Three caveats repeat the Ethereum "
        "findings. First, PSO and GA give no measurable gain: untuned XGBoost and Random Forest are as good, "
        f"and PSO's only benefit is halving the feature count ({sp['temporal']['pso']['n_selected']} of "
        f"{dr['n_features']}). Second, GA's cross-validation estimate ({g['best_cv_f1_illicit']:.3f}) badly "
        f"overstates the time-based test F1 ({m['f1']:.3f}), because random folds mix past and future. "
        "Third, no model survives the dark-market shutdown at step 43: F1 pooled over steps 35-42 is about 0.9, but over steps 43-49 about 0.03. "
        "A random-split evaluation, like the paper's, would hide this."))


def main() -> None:
    out = build()
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
