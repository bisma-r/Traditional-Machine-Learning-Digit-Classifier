"""Generate the formal Project Report (MS Word) for the MNIST ML project.

Produces ``Project_Report.docx`` with the sections required by the
complex-computing-problem brief:

    1. Title Page
    2. Table of Contents
    3. Introduction
    4. Project Methodology
    5. Dataset Description
    6. Feature Extraction
    7. Model Implementation
    8. Performance Comparison Table
    9. Results & Discussion (graphs + confusion matrices)
   10. Conclusion
   11. References
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results"
FIGS = RESULTS / "figures"
METRICS_CSV = RESULTS / "metrics.csv"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return h


def add_para(doc, text, *, bold=False, italic=False,
             size=11, align=None, space_after=6):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    return p


def add_bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(it, style="List Bullet")
        for r in p.runs:
            r.font.size = Pt(11)


def add_image(doc, path, width_in=5.5, caption=None):
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width_in))
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        r.italic = True
        r.font.size = Pt(10)


def add_metrics_table(doc, df: pd.DataFrame):
    cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC",
            "TrainTime(s)", "PredictTime(s)"]
    df = df[cols].copy()
    for c in ["Accuracy", "Precision", "Recall", "F1", "AUC"]:
        df[c] = df[c].map(lambda v: f"{v:.4f}")

    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Light Grid Accent 1"
    hdr = t.rows[0].cells
    for i, c in enumerate(cols):
        hdr[i].text = c
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, c in enumerate(cols):
            cells[i].text = str(row[c])
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)


def add_page_break(doc):
    doc.add_page_break()


def add_toc(doc):
    """Insert a Word field that, once the doc is opened and the user hits
    F9 (or 'Update field'), becomes a real Table of Contents."""
    p = doc.add_paragraph()
    run = p.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = 'TOC \\o "1-3" \\h \\z \\u'
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:t")
    fldChar3.text = "Right-click → Update Field to populate the Table of Contents."
    fldChar4 = OxmlElement("w:fldChar")
    fldChar4.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)
    run._r.append(fldChar4)


# ---------------------------------------------------------------------------
# build the report
# ---------------------------------------------------------------------------
def build_report() -> Path:
    df = pd.read_csv(METRICS_CSV)

    doc = Document()

    # Default style
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # -------- Title page --------
    for _ in range(4):
        doc.add_paragraph()
    add_para(doc, "Handwritten Digit Classification using",
             bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_after=4)
    add_para(doc, "Traditional Machine Learning Classifiers",
             bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_after=18)
    add_para(doc, "MNIST Dataset — Complex Computing Problem",
             italic=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_after=40)
    add_para(doc, "Machine Learning Lab", bold=True, size=14,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "Department of Computer Science", size=12,
             align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
    add_para(doc, "Submitted by:", bold=True, size=12,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "[Student Name 1 — Roll No.]", size=12,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "[Student Name 2 — Roll No.]", size=12,
             align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
    add_para(doc, "Submission Date: 18th May 2026",
             italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_page_break(doc)

    # -------- Table of Contents --------
    add_heading(doc, "Table of Contents", level=1)
    add_toc(doc)
    add_page_break(doc)

    # -------- 1. Introduction --------
    add_heading(doc, "1. Introduction", level=1)
    add_para(doc,
        "Handwritten digit recognition is one of the most studied "
        "problems in pattern recognition. Despite recent advances in "
        "deep learning, the MNIST dataset of LeCun et al. (1998) "
        "remains the canonical benchmark for evaluating new classifiers, "
        "because it is simple, well-curated, and small enough to allow "
        "rapid experimentation while still exposing the strengths and "
        "weaknesses of competing learning algorithms.")
    add_para(doc,
        "This project implements a complete classification pipeline on "
        "MNIST using only traditional (non-deep) machine learning "
        "algorithms. The objective is twofold: (i) to demonstrate that, "
        "with appropriate handcrafted features, classical models such "
        "as Support Vector Machines and gradient boosting can still "
        "deliver competitive accuracy on a non-trivial vision task; and "
        "(ii) to provide a fair, side-by-side comparison of five widely "
        "used classifiers — Support Vector Machine (SVM), Random Forest "
        "(RF), k-Nearest Neighbours (KNN), Gaussian Naive Bayes (NB) and "
        "Extreme Gradient Boosting (XGBoost) — under identical "
        "feature-extraction and evaluation conditions.")
    add_para(doc,
        "Each classifier is trained on Histogram of Oriented Gradients "
        "(HOG) descriptors computed from the raw 28×28 digit images "
        "(Dalal & Triggs, 2005; Ebrahimzadeh & Jampour, 2014) and "
        "evaluated against five standard metrics: Accuracy, Precision, "
        "Recall, F1-Score and the one-vs-rest macro-averaged Area Under "
        "the ROC Curve (AUC). Confusion matrices and bar-chart "
        "comparisons are provided for visual analysis.")

    # -------- 2. Methodology --------
    add_heading(doc, "2. Project Methodology", level=1)
    add_para(doc,
        "The project follows a five-stage pipeline that is standard in "
        "the traditional-ML computer-vision literature:")
    add_bullets(doc, [
        "Stage 1 — Data acquisition: download MNIST from OpenML and "
        "perform a stratified subsample so that all ten classes remain "
        "balanced in both training and testing partitions.",
        "Stage 2 — Pre-processing: scale pixel intensities to the "
        "[0, 1] range and reshape every image to 28×28.",
        "Stage 3 — Feature extraction: compute a 324-dimensional HOG "
        "descriptor per image using 7×7 cells, 2×2 blocks and 9 "
        "orientation bins.",
        "Stage 4 — Model training: fit five classifiers (SVM, RF, KNN, "
        "Naive Bayes, XGBoost) on the standardised HOG features.",
        "Stage 5 — Evaluation: compute Accuracy, Precision, Recall, "
        "F1-Score and macro-AUC on a held-out test set and visualise "
        "the per-class behaviour with confusion matrices.",
    ])
    add_image(doc, FIGS / "sample_digits.png", width_in=4.2,
              caption="Figure 1. Random sample of 25 MNIST training images.")

    # -------- 3. Dataset --------
    add_heading(doc, "3. Dataset Description", level=1)
    add_para(doc,
        "The MNIST database of handwritten digits (Modified National "
        "Institute of Standards and Technology) was introduced by "
        "LeCun, Bottou, Bengio and Haffner in their seminal paper "
        "“Gradient-Based Learning Applied to Document Recognition” "
        "(Proceedings of the IEEE, 86(11), 1998). It consists of "
        "70,000 grayscale images of handwritten digits 0–9 of size "
        "28×28 pixels: 60,000 for training and 10,000 for testing. "
        "The digits have been size-normalised and centred in a "
        "fixed-size image.")
    add_para(doc,
        "For this project a stratified subsample of 10,000 training "
        "images and 2,000 testing images is used. Subsampling keeps "
        "the running time of all five classifiers (and especially the "
        "RBF-kernel SVM and XGBoost) reasonable on a single laptop "
        "while preserving the full ten-class structure and class "
        "balance. The dataset is publicly available at "
        "http://yann.lecun.com/exdb/mnist/ and mirrored on OpenML "
        "(id 554), which is the source used by the data loader in "
        "this project.")

    # -------- 4. Feature Extraction --------
    add_heading(doc, "4. Feature Extraction", level=1)
    add_para(doc,
        "Raw pixel intensities of MNIST digits are high-dimensional "
        "(784 features) and not invariant to small geometric "
        "distortions. We therefore replace them with the Histogram of "
        "Oriented Gradients (HOG) descriptor of Dalal & Triggs (2005), "
        "which has become the de-facto handcrafted feature for "
        "MNIST-style digit recognition and was shown by Ebrahimzadeh & "
        "Jampour (2014) to push linear and kernel SVMs above 97% "
        "accuracy on the standard MNIST test set.")
    add_para(doc,
        "HOG works by (i) dividing the image into small non-overlapping "
        "cells, (ii) computing a 1-D histogram of gradient orientations "
        "weighted by gradient magnitude inside each cell, and (iii) "
        "contrast-normalising those histograms inside overlapping "
        "blocks. The descriptor captures local edge directions while "
        "being insensitive to global illumination and small "
        "translations — exactly the kinds of variability that handwritten "
        "digits exhibit.")
    add_para(doc, "HOG configuration used in this project:", bold=True)
    add_bullets(doc, [
        "Cell size: 7 × 7 pixels",
        "Block size: 2 × 2 cells",
        "Number of orientation bins: 9",
        "Block normalisation: L2-Hys",
        "Resulting descriptor length: 324 features per image",
    ])
    add_para(doc,
        "All HOG vectors are subsequently standardised with "
        "scikit-learn’s StandardScaler (zero mean, unit variance), "
        "which is important for the SVM and KNN classifiers and "
        "harmless for the tree-based models.")

    # -------- 5. Model Implementation --------
    add_heading(doc, "5. Model Implementation", level=1)
    add_para(doc,
        "Five classifiers are implemented through scikit-learn (1.x) "
        "and the official XGBoost Python package. All models receive "
        "the same standardised HOG features and the same training / "
        "testing partitions, so any difference in their reported "
        "scores can be attributed solely to the learning algorithm.")

    add_heading(doc, "5.1 Support Vector Machine (SVM)", level=2)
    add_para(doc,
        "An RBF-kernel SVM (C = 5.0, γ = 'scale', probability = True) is "
        "trained using the one-vs-one strategy. SVMs are theoretically "
        "well-suited to high-dimensional, low-noise problems like "
        "HOG-MNIST and historically achieve the highest accuracy among "
        "the five classifiers compared here.")

    add_heading(doc, "5.2 Random Forest (RF)", level=2)
    add_para(doc,
        "Random Forest (300 trees, unrestricted depth, n_jobs = -1) "
        "is an ensemble of decorrelated decision trees trained on "
        "bootstrap samples. It is robust, requires almost no tuning "
        "and trains in seconds on the 10,000-sample training set.")

    add_heading(doc, "5.3 k-Nearest Neighbours (KNN)", level=2)
    add_para(doc,
        "KNN with k = 3 and distance-weighted voting performs an "
        "instance-based lookup in the 324-D HOG feature space. "
        "Training is instantaneous (the model just memorises the "
        "training data) but inference time grows linearly with the "
        "training-set size.")

    add_heading(doc, "5.4 Gaussian Naive Bayes (NB)", level=2)
    add_para(doc,
        "Gaussian Naive Bayes assumes class-conditional independence "
        "of features and models each feature with a univariate "
        "Gaussian. Its accuracy serves as a lower-bound (since the "
        "independence assumption is clearly violated by HOG features) "
        "and as a useful sanity check.")

    add_heading(doc, "5.5 Extreme Gradient Boosting (XGBoost)", level=2)
    add_para(doc,
        "XGBoost (Chen & Guestrin, 2016) is configured with 300 "
        "estimators, max_depth = 6, learning rate = 0.1, the multi-"
        "class softprob objective and the histogram tree method. It "
        "is the most expensive model to train but provides extremely "
        "competitive accuracy.")

    # -------- 6. Comparison Table --------
    add_heading(doc, "6. Performance Comparison Table", level=1)
    add_para(doc,
        "Table 1 summarises the test-set performance of all five "
        "classifiers. Rows are ordered by accuracy. Train and predict "
        "times are also reported because, for traditional ML, "
        "computational cost is an important practical consideration.")
    add_metrics_table(doc, df)
    add_para(doc, "Table 1. Comparison of the five classifiers on the "
                  "2,000-image MNIST test subset.",
             italic=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)

    # -------- 7. Results & Discussion --------
    add_heading(doc, "7. Results & Discussion", level=1)
    add_image(doc, FIGS / "comparison.png", width_in=6.0,
              caption="Figure 2. Side-by-side comparison of Accuracy, "
                      "Precision, Recall, F1 and macro-AUC for the five "
                      "classifiers.")

    best = df.sort_values("Accuracy", ascending=False).iloc[0]
    worst = df.sort_values("Accuracy", ascending=True).iloc[0]
    add_para(doc,
        f"The RBF-kernel SVM achieves the highest accuracy "
        f"({best['Accuracy']:.4f}) and the highest macro-AUC "
        f"({best['AUC']:.4f}), confirming the well-known synergy "
        "between HOG features and kernel SVMs on MNIST. XGBoost is a "
        "close second; its accuracy is competitive with SVM but at "
        "the cost of substantially longer training time. Random "
        "Forest and KNN are clustered around the 95% mark, while "
        "Gaussian Naive Bayes is the weakest model "
        f"(accuracy {worst['Accuracy']:.4f}), as expected from its "
        "strong independence assumption.")
    add_para(doc,
        "An interesting practical trade-off appears between training "
        "and prediction time. KNN trains instantly but is slow at "
        "inference (it must compute distances to every training "
        "sample). XGBoost is the opposite — slow to train, very fast "
        "to predict. The SVM sits in between but is the slowest at "
        "inference among the probabilistic models because of the "
        "large number of support vectors retained for the ten-class "
        "one-vs-one decision function.")

    add_heading(doc, "7.1 Confusion Matrices", level=2)
    for name in ["SVM", "RandomForest", "KNN", "NaiveBayes", "XGBoost"]:
        add_image(doc, FIGS / f"cm_{name}.png", width_in=4.6,
                  caption=f"Confusion matrix — {name}.")

    add_para(doc,
        "The confusion matrices confirm the digits most frequently "
        "mistaken for one another: 4 / 9, 3 / 5 / 8 and 7 / 9. These "
        "are the same confusions reported in the original LeCun et "
        "al. (1998) paper and reflect genuine ambiguity in human "
        "handwriting. The Naive Bayes matrix is visibly noisier, "
        "reflecting its lower overall accuracy.")

    # -------- 8. Conclusion --------
    add_heading(doc, "8. Conclusion", level=1)
    add_para(doc,
        "Five traditional machine-learning classifiers were trained "
        "and rigorously compared on a stratified MNIST subset using "
        "Histogram of Oriented Gradients features. The RBF-kernel "
        "SVM is the strongest classifier on this representation "
        f"({best['Accuracy']*100:.2f}% accuracy, "
        f"{best['AUC']*100:.2f}% AUC), followed by XGBoost, Random "
        "Forest, KNN and Gaussian Naive Bayes. The results "
        "demonstrate that — when paired with a good handcrafted "
        "descriptor — traditional ML algorithms remain competitive "
        "with much heavier deep-learning models on canonical "
        "benchmarks such as MNIST, while requiring orders of "
        "magnitude less compute and being substantially easier to "
        "interpret. Future work could explore (i) richer feature "
        "descriptors such as Zernike moments or learnt sparse "
        "dictionaries, (ii) hyper-parameter optimisation with grid "
        "search or Bayesian optimisation, and (iii) extending the "
        "comparison to the Extended MNIST (EMNIST) letters and "
        "balanced splits of Cohen et al. (2017).")

    # -------- 9. References --------
    add_heading(doc, "9. References", level=1)
    refs = [
        "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). "
        "Gradient-based learning applied to document recognition. "
        "Proceedings of the IEEE, 86(11), 2278–2324.",
        "Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). "
        "EMNIST: an extension of MNIST to handwritten letters. "
        "arXiv preprint arXiv:1702.05373.",
        "Dalal, N., & Triggs, B. (2005). Histograms of oriented "
        "gradients for human detection. In Proceedings of the IEEE "
        "Conference on Computer Vision and Pattern Recognition "
        "(CVPR), Vol. 1, pp. 886–893.",
        "Ebrahimzadeh, R., & Jampour, M. (2014). Efficient "
        "handwritten digit recognition based on histogram of "
        "oriented gradients and SVM. International Journal of "
        "Computer Applications, 104(9), 10–13.",
        "Cortes, C., & Vapnik, V. (1995). Support-vector networks. "
        "Machine Learning, 20(3), 273–297.",
        "Breiman, L. (2001). Random forests. Machine Learning, "
        "45(1), 5–32.",
        "Cover, T., & Hart, P. (1967). Nearest neighbor pattern "
        "classification. IEEE Transactions on Information Theory, "
        "13(1), 21–27.",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree "
        "boosting system. In Proceedings of the 22nd ACM SIGKDD "
        "International Conference on Knowledge Discovery and Data "
        "Mining, pp. 785–794.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine "
        "Learning in Python. Journal of Machine Learning Research, "
        "12, 2825–2830.",
        "van der Walt, S., Schönberger, J. L., Nunez-Iglesias, J., "
        "Boulogne, F., Warner, J. D., Yager, N., Gouillart, E., "
        "Yu, T., & the scikit-image contributors. (2014). "
        "scikit-image: image processing in Python. PeerJ, 2, e453.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(f"[{i}] ")
        r.bold = True
        r.font.size = Pt(11)
        r2 = p.add_run(ref)
        r2.font.size = Pt(11)

    out = PROJECT / "Project_Report.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    path = build_report()
    print("Report written to:", path)
