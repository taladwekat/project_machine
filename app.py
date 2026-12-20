from pathlib import Path
import webbrowser
from threading import Timer

import joblib
import pandas as pd
from flask import Flask, render_template, request
from werkzeug.serving import make_server

app = Flask(__name__)
root = Path(__file__).parent
bundle = joblib.load(root / "results/model.joblib")
names = bundle["names"]
fields = ["الأول","الثاني","الثالث","الرابع","الخامس","السادس",
          "مجموع النقرات","الموارد المختلفة","محاولات سابقة للمساق","الوحدات الدراسية المسجّلة",
          "تسليم الواجب الأول","علامة الواجب من 100"]
limits = [7]*6 + [1000000,100000,100,1000,1,100]
examples = [[2,1,0,1,0,0,25,6,1,120,1,32], [4,4,5,4,5,4,410,33,0,60,1,91]]


def parse(values):
    row = []
    for i, value in enumerate(values):
        if i == 11 and not value:
            row.append(float("nan"))
            continue
        if not value.isdecimal() or len(value)>8 or int(value)>limits[i]:
            raise ValueError("راجعي قيمة حقل " + fields[i])
        row.append(int(value))
    days = sum(row[:6])
    clicks, resources = row[6:8]
    if clicks < max(days,resources) or bool(days)!=bool(clicks) or bool(resources)!=bool(clicks):
        raise ValueError("راجعي النشاط. كل يوم نشط وكل مورد يحتاج نقرة على الأقل، وعند انعدام النشاط تكون القيم كلها صفرًا.")
    if not row[9]:
        raise ValueError("أدخلي عدد الوحدات المسجّلة، ابتداءً من وحدة واحدة.")
    if not row[10] and values[11]:
        raise ValueError("اتركي العلامة فارغة إذا لم يُسلّم الواجب.")
    return row


@app.route("/", methods=["GET","POST"])
def home():
    values = [request.form.get(key,"").strip() for key in names]
    score = error = None
    if request.method == "POST":
        try:
            row = parse(values)
            frame = pd.DataFrame([row], columns=names)
            score = float(bundle["model"].predict_proba(frame)[0,1])
        except ValueError as exc:
            error = str(exc)
    return render_template("index.html", values=values, names=names, fields=fields, limits=limits,
                           score=score, threshold=bundle["threshold"], error=error, examples=examples)


if __name__ == "__main__":
    try:
        server = make_server("127.0.0.1", 5055, app)
    except (OSError, SystemExit):
        server = make_server("127.0.0.1", 0, app)
    url = f"http://127.0.0.1:{server.server_port}"
    print("Open",url,"| Ctrl+C to stop",flush=True)
    Timer(.5, webbrowser.open, args=[url]).start()
    server.serve_forever()
