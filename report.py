import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

p = Path("results")
audit = json.loads((p/"audit.json").read_text())
test = pd.read_csv(p/"test.csv")
stress = pd.read_csv(p/"stress.csv")
trials = pd.read_csv(p/"trials.csv")
val = pd.read_csv(p/"validation.csv")
cases = pd.read_csv(p/"case_scores.csv")
tree = trials[trials.model=="Tree"]
fig, ax = plt.subplots(figsize=(6,2.6), layout="constrained")
for col, label in [("train_auc","Train"),("cv_auc","Cross-validation")]:
    ax.plot(range(4), tree[col], color="#712eda" if col=="train_auc" else "#18131e", marker="o", label=label)
ax.set(xticks=range(4), xticklabels=["1","4","10","Unlimited"], xlabel="Decision-tree maximum depth", ylabel="ROC-AUC")
ax.legend()
fig.savefig(p/"depth.png",dpi=150)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6,2.4), layout="constrained")
ax.barh(stress.scenario, stress.cost, color="#7341C9")
ax.invert_yaxis()
ax.set_xlabel("Weighted error cost (FP + 2 × FN)")
fig.savefig(p/"stress.png",dpi=150)
plt.close(fig)
styles=getSampleStyleSheet()
styles["BodyText"].leading=15
story=[]


def para(s):
    story.extend([Paragraph(s,styles["BodyText"]),Spacer(1,11)])


def page(title, first=False):
    if not first:
        story.append(PageBreak())
    story.extend([Paragraph(title,styles["Title"]),Spacer(1,18)])


def table(frame):
    rows=[frame.columns.tolist()] + [[f"{v:.3f}" if isinstance(v,float) else str(v) for v in r]
                                      for r in frame.itertuples(index=False,name=None)]
    t=Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#50219D")),
                          ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                          ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f2edfa")]),
                          ("BOTTOMPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),7)]))
    story.extend([t,Spacer(1,16)])


styles["Title"].textColor=colors.HexColor("#5724a8")
styles["Title"].alignment=0
styles["BodyText"].fontSize=11
styles["BodyText"].leading=16
page("SANAD | Early student support",True)
para("<b>An-Najah National University | Computer Engineering</b><br/>Data Mining and Machine Learning | Technical report")
para("<b>Prepared by</b><br/>Tala Dweikat | 12111966<br/>Dalal Abdullah | 12112260")
para("<b>Decision at the end of week six</b><br/>An academic adviser must decide which active students to invite for a short, voluntary check-in. The adviser sees a recommendation and a score. Students continue to receive routine support regardless of the output.")
para("<b>What the model learns</b><br/>For each eligible registration, the target is 1 for a later Fail or Withdrawn outcome and 0 for Pass or Distinction. This outcome is a proxy for possible support needs. The dataset contains no direct measure of who would benefit from a meeting.")
para("<b>Cost assumption</b><br/>A missed alert costs two units because the opportunity to offer help may be lost. An unnecessary alert costs one unit of adviser time. The resulting objective is FP + 2 × FN. These units express a design assumption. A real department would need to check workload and student preferences.")
para("<b>Result</b><br/>The selected forest flagged 421 of 520 later failures or withdrawals. It also flagged 353 of 750 successful registrations. Out of 1,270 cases, 774 would receive an invitation. This workload is an important constraint on use.")
para("<b>Source and attribution</b><br/>Kuzilek, Hlosta and Zdrahal (2017). Open University Learning Analytics Dataset. Scientific Data 4, 170171. CC BY 4.0. This project filters module BBB, groups platform records and creates a binary outcome.<br/>https://doi.org/10.24432/C5KK69<br/>https://creativecommons.org/licenses/by/4.0/")
page("Cohort and feature dictionary")
para("The extract represents 6,352 registrations by 6,224 students across four offerings of module BBB. Include registrations recorded by day 41 and exclude withdrawals on or before that day. The positive class has 2,600 registrations (40.9%). The decision concerns students still enrolled at the cutoff.")
para("<b>Inputs 1 to 6 | week_0 through week_5</b><br/>Number of distinct days with positive platform clicks in each seven-day window, from days 0–6 through 35–41. Each ranges from zero to seven. A student who studies offline can have low recorded activity.")
para("<b>Inputs 7 and 8 | clicks and resources</b><br/>Total recorded clicks and number of distinct site IDs visited in the same six weeks. Zero represents no recorded activity.")
para("<b>Inputs 9 and 10 | num_of_prev_attempts and studied_credits</b><br/>Previous attempts at this module and the recorded study load in Open University credits. Credit scales differ across institutions.")
para("<b>Inputs 11 and 12 | submitted and score</b><br/>A binary indicator for a non-banked submission of the first tutor-marked assignment by day 41 and its mark on a 0–100 scale. A missing mark stays blank. The historical data gives submission dates but lacks grade-release timestamps. Availability by week six is an assumption requiring verification before reuse.")
para("<b>Excluded columns</b><br/>group is an anonymous student code used for splitting. risk is the target. Student IDs, final outcomes, withdrawal dates and demographic attributes are excluded from model inputs. The data preparation script reads the original UCI ZIP.")
page("Validation and leakage controls")
table(pd.DataFrame([(k,*v) for k,v in audit["splits"].items()],columns=["Partition","Registrations","Positive cases"]))
para("Seed 42 fixes stratified group splits. One of five folds becomes the test set, then one of four remaining development folds becomes validation. All registrations from a student stay together. Identical feature values across different students are possible. There are 256 repeated input vectors beyond first occurrences.")
para("Training contains 349 missing cells. Each fold learns medians only from its own training rows. Submission status preserves the difference between a missing mark and a recorded zero. The same pipeline handles new cases.")
para("A 1.5 IQR rule flags at least one value in 1,472 training rows. Median clicks are 139, the 99th percentile is 1,617 and the maximum is 5,598. A narrow range on sparse inputs such as previous attempts can trigger flags. We retained plausible observations and tested standardization.")
para("Four grouped folds compare all settings by mean ROC-AUC. The selected setting per family is refitted on the training partition. Validation chooses a score cutoff and model family by minimum weighted cost. The holdout is used only after that selection. This design estimates performance on different students in the same historical offerings. It does not establish generalization to a future term.")
para("<b>Independent KNN check</b><br/>NumPy sorts squared Euclidean distances and averages the five nearest binary labels. On the same 1,270 standardized validation rows, scratch and sklearn brute-force KNN agree on all decisions and votes. Stable sorting resolves equal distances by training order.")
page("Controlled experiments")
para("<b>Distance and scale</b><br/>At K = 15, raw KNN yields a CV ROC-AUC of 0.682. Standardizing raises it to 0.709. Click counts span thousands while weekly days span seven. Scaling reduces the influence of units on the distance. At K = 3 the gain is less than 0.001.")
para("<b>Feature selection</b><br/>At C = 0.1, logistic regression with 12 features reaches 0.735 CV AUC. Selecting six using each fold's ANOVA F ranking yields 0.721. Marginal selection can discard information useful when combined with other inputs.")
story.append(Image(str(p/"depth.png"),width=430,height=186))
para("<b>Tree capacity</b><br/>Depth 1 underfits at 0.595 on both training and CV. Depth 4 reaches 0.741 and 0.714. An unlimited tree almost perfectly ranks training cases but drops to 0.604 on CV, showing overfitting.")
para("The 100-tree forest improves from 0.729 to 0.737 CV AUC when minimum leaf size rises from one to four. Gaussian Naive Bayes performs best at smoothing 1e-9. The full 21-row trial log preserves lower-performing settings.")
page("Model selection and test results")
para("Validation scans unique scores plus an all-negative option. Scores at or above the cutoff trigger outreach. Equal costs favor the higher threshold. The prior baseline assigns one score and the selected rule flags everyone.")
table(val[["model","threshold","FP","FN","cost"]])
para("The forest minimizes validation cost at 580. Its threshold is approximately 0.3124. The table below gives holdout metrics and full confusion counts using the validation thresholds. AUC means ROC-AUC.")
table(test[["model","precision","recall","f1","auc","TN","FP","FN","TP","cost"]])
para("Forest test cost = 353 + 2 × 99 = 551. At the default 0.50, 101 false positives and 253 false negatives cost 607. Lowering the threshold catches 154 additional cases at the expense of 252 additional false alerts. The net saving is 56 units.")
para("Precision of 0.544 means 421 of 774 invitations concern later adverse outcomes. Recall of 0.810 means 421 of 520 adverse outcomes are flagged. These proportions concern historical outcomes. The data cannot establish whether outreach changes those outcomes.")
page("Stress tests and error analysis")
table(stress[["scenario","precision","recall","auc","FP","FN","cost"]])
story.append(Image(str(p/"stress.png"),width=430,height=172))
para("Independent copies of the test features receive random masking of 15% of cells, weekly count errors of -1, 0 or +1 clipped to 0–7, or a 40% reduction in recorded activity rounded to integers. The frozen pipeline and cutoff are reused.")
para("Missing inputs cause the largest loss. The activity shift slightly reduces cost while AUC falls. Nine fewer misses outweigh sixteen extra false alerts. These perturbations are illustrative and may break real feature relationships.")
para("<b>Missed case, row 21</b><br/>The student submitted a mark of 75 and logged 234 clicks. The score of 0.262 fell below the cutoff despite a later adverse outcome. Early activity cannot capture later changes in circumstances.")
para("<b>Extra alert, row 24</b><br/>The student logged zero days in week six, earned 68 and eventually passed or earned distinction. The score of 0.494 triggered outreach. A quiet week can reflect study away from the platform. These examples describe observed inputs and do not identify causal effects.")
page("Application and reproduction")
para("<b>Running the project</b><br/>On Windows with Python 3.12, extract the package and open START.bat. It creates an isolated environment, installs pinned dependencies and starts the local Flask application. A trained pipeline is included. The README covers manual execution, rebuilding data and reproducing the results.")
para("<b>Using the form</b><br/>Choose a sample profile or enter six weekly activity counts, total clicks, distinct resources, prior attempts, credits, submission and the available mark. The chart reflects current values. Editing a field clears the previous recommendation. The low-activity example scores 0.7945 and the active example scores 0.1445.")
para("<b>Interpretation and safeguards</b><br/>The model score is uncalibrated. The adviser should discuss context, especially access to online resources and missing grades. The model should never determine marks, enrolment or eligibility for services. Compare outcomes across groups and assess capacity before any institutional pilot.")
para("<b>Limitations</b><br/>One historical UK course limits transferability. User-entered examples may be outside the training distribution. No local validation at An-Najah or assessment of intervention benefit has been conducted. A next study could hold out a later term and compare models with and without marks.")
para("<b>AI assistance and authorship</b><br/>Codex assisted in data preparation, code generation, training, evaluation, interface design and report drafting. The accompanying contribution statement identifies generated work and records verified contributions and assigns interface verification and model evaluation between the two students.")
def footer(canvas,doc):
    canvas.setFillColor(colors.HexColor("#5724a8"))
    canvas.drawString(72,40,"SANAD   /   STUDENT SUPPORT")
    canvas.drawRightString(doc.pagesize[0]-72,40,str(doc.page))
SimpleDocTemplate("Technical_Report.pdf",leftMargin=60,rightMargin=60,topMargin=55,bottomMargin=62).build(story,onFirstPage=footer,onLaterPages=footer)
