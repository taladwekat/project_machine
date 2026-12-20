"""Rebuild the included BBB extract with python prepare.py path/to/oulad.zip."""
import sys
from zipfile import ZipFile
import pandas as pd

archive = ZipFile(sys.argv[1])
keys = ["code_presentation", "id_student"]


def read(name):
    df = pd.read_csv(archive.open(name+".csv"), na_values="?")
    return df.query("code_module == 'BBB'") if "code_module" in df else df


students = read("studentInfo").merge(read("studentRegistration"), on=keys+["code_module"])
students = students[(students.date_registration <= 41) &
                    (students.date_unregistration.isna() | (students.date_unregistration > 41))]
first = read("assessments").query("assessment_type == 'TMA'").sort_values("date").drop_duplicates("code_presentation")
grades = read("studentAssessment").merge(first, on="id_assessment")
grades = grades.query("date_submitted <= 41 and is_banked == 0").assign(submitted=1)
chunks = pd.read_csv(archive.open("studentVle.csv"), chunksize=400000)
activity = pd.concat([c.query("code_module == 'BBB' and 0 <= date <= 41 and sum_click > 0") for c in chunks])
activity["week"] = activity.date // 7
weeks = activity.groupby(keys+["week"]).date.nunique().unstack().add_prefix("week_")
usage = activity.groupby(keys).agg(clicks=("sum_click","sum"), resources=("id_site","nunique"))
df = students.set_index(keys).join(weeks).join(usage).join(grades.set_index(keys)[["submitted","score"]])
cols = list(weeks.columns)+["clicks","resources","num_of_prev_attempts","studied_credits","submitted"]
df[cols] = df[cols].fillna(0).astype(int)
df["risk"] = df.final_result.isin(["Fail","Withdrawn"]).astype(int)
df["group"] = pd.factorize(df.index.get_level_values("id_student"))[0]
df[["group"]+cols+["score","risk"]].to_csv("data/early.csv", index=False)
print(df[cols+["score","risk"]].describe().T)
