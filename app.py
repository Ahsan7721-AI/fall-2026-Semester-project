"""
Programming for AI - 20 Marks Project
------------------------------------
Project: AI Student Performance Analyzer & Predictor
Student: Ahsan Malik (BSAI, 3rd Semester)
University: The Islamia University of Bahawalpur

Libraries used:
    1. pandas  -> CSV reading, data cleaning, filtering, grouping, report export
    2. NumPy   -> mean/median/std, grade logic, correlation, linear regression

No extra web framework is required. The website runs on Python's built-in
http.server, so the project only needs NumPy and pandas.

Run:
    pip install -r requirements.txt
    python app.py
Then open: http://localhost:8000
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import html

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "students.csv"
SUBJECTS = ["Programming", "Mathematics", "English", "AI_Basics"]
NUMERIC_COLUMNS = ["Attendance_Percent", "Study_Hours"] + SUBJECTS


# ---------------------------------------------------------------------------
# 1) DATA LOADING + CLEANING  (pandas + NumPy)
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load the CSV with pandas and clean it for analysis."""
    df = pd.read_csv(DATA_FILE)                       # pandas: read CSV file
    df = df.drop_duplicates(subset=["Student_ID"])    # pandas: remove duplicates

    # Convert numeric columns safely; bad/empty values become NaN.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Fill missing values with the median of that column (pandas).
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(df[NUMERIC_COLUMNS].median())

    # Keep marks/attendance inside 0-100 and study hours inside 0-24 (NumPy).
    for column in ["Attendance_Percent"] + SUBJECTS:
        df[column] = np.clip(df[column], 0, 100)
    df["Study_Hours"] = np.clip(df["Study_Hours"], 0, 24)

    # NumPy calculations across the subject columns.
    marks = df[SUBJECTS].to_numpy(dtype=float)        # pandas -> NumPy array
    df["Total"] = np.sum(marks, axis=1)               # NumPy: row-wise total
    df["Average"] = np.round(np.mean(marks, axis=1), 2)  # NumPy: row-wise mean

    # Grade and result using NumPy conditional logic.
    df["Grade"] = np.select(
        [df["Average"] >= 85, df["Average"] >= 75, df["Average"] >= 65,
         df["Average"] >= 50],
        ["A", "B", "C", "D"],
        default="F",
    )
    df["Result"] = np.where(df["Average"] >= 50, "Pass", "Fail")
    return df


# ---------------------------------------------------------------------------
# 2) ANALYSIS  (NumPy statistics + pandas grouping)
# ---------------------------------------------------------------------------
def analyse(df: pd.DataFrame) -> dict:
    """Calculate dashboard statistics."""
    averages = df["Average"].to_numpy(dtype=float)
    return {
        "total_students": len(df),
        "class_average": round(float(np.mean(averages)), 2),     # NumPy mean
        "median": round(float(np.median(averages)), 2),          # NumPy median
        "std_dev": round(float(np.std(averages)), 2),            # NumPy std
        "highest": round(float(np.max(averages)), 2),            # NumPy max
        "lowest": round(float(np.min(averages)), 2),             # NumPy min
        "pass_percent": round(float(np.mean(df["Result"] == "Pass") * 100), 1),
        "subject_averages": df[SUBJECTS].mean().round(2),        # pandas mean
        "grade_counts": df["Grade"].value_counts().reindex(
            ["A", "B", "C", "D", "F"], fill_value=0),            # pandas count
        "top_students": df.sort_values("Average", ascending=False).head(5),
        # NumPy correlation: how strongly study/attendance relate to average.
        "study_correlation": round(float(np.corrcoef(
            df["Study_Hours"], df["Average"])[0, 1]), 2),
        "attendance_correlation": round(float(np.corrcoef(
            df["Attendance_Percent"], df["Average"])[0, 1]), 2),
    }


# ---------------------------------------------------------------------------
# 3) PREDICTION  (Linear Regression implemented with NumPy)
# ---------------------------------------------------------------------------
def predict_average(df: pd.DataFrame, attendance: float, study_hours: float) -> float:
    """
    Predict a student's average from attendance + study hours.

    Model: Average = b0 + b1*Attendance + b2*Study_Hours
    Coefficients are found with NumPy least squares (np.linalg.lstsq),
    which is the same mathematics behind linear regression in AI/ML.
    """
    x = np.column_stack([
        np.ones(len(df)),                    # intercept column
        df["Attendance_Percent"].to_numpy(dtype=float),
        df["Study_Hours"].to_numpy(dtype=float),
    ])
    y = df["Average"].to_numpy(dtype=float)
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    prediction = coefficients @ np.array([1, attendance, study_hours])
    return round(float(np.clip(prediction, 0, 100)), 2)


def grade_for(average: float) -> str:
    return ("A" if average >= 85 else "B" if average >= 75 else
            "C" if average >= 65 else "D" if average >= 50 else "F")


# ---------------------------------------------------------------------------
# 4) WEBSITE UI
# ---------------------------------------------------------------------------
CSS = """
*{box-sizing:border-box} body{margin:0;font-family:Arial,sans-serif;background:#0f172a;color:#e2e8f0}
header{padding:38px 20px;text-align:center;background:linear-gradient(135deg,#0ea5e9,#6366f1)}
header h1{margin:0 0 8px;font-size:34px} header p{margin:4px;opacity:.92}
main{max-width:1150px;margin:auto;padding:24px 16px 50px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:14px}
.card,.panel{background:#1e293b;border:1px solid #334155;border-radius:16px;padding:18px}
.card span{color:#94a3b8;font-size:13px}.card strong{display:block;font-size:28px;margin-top:6px;color:#38bdf8}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;margin-top:16px}
.panel{margin-top:16px}.grid .panel{margin-top:0} h2{margin-top:0;color:#f8fafc}
.bar-row{display:grid;grid-template-columns:130px 1fr 55px;gap:10px;align-items:center;margin:12px 0}
.bar{height:14px;background:#334155;border-radius:99px;overflow:hidden}
.fill{height:100%;background:linear-gradient(90deg,#38bdf8,#818cf8)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:10px 8px;text-align:left;border-bottom:1px solid #334155}
th{color:#7dd3fc}.badge{padding:3px 9px;border-radius:99px;background:#164e63;color:#a5f3fc;font-weight:bold}
form{display:grid;gap:10px}label{font-size:14px;color:#cbd5e1}
input,select{width:100%;padding:11px;border-radius:10px;border:1px solid #475569;background:#0f172a;color:white}
button,a.button{border:0;border-radius:10px;padding:12px 16px;background:#0284c7;color:white;font-weight:bold;cursor:pointer;text-decoration:none;text-align:center}
button:hover,a.button:hover{background:#0369a1}.notice{background:#14532d;border:1px solid #22c55e;padding:14px;border-radius:12px;margin-bottom:16px}
.prediction{font-size:20px;background:#312e81;padding:16px;border-radius:12px}.small{color:#94a3b8;font-size:14px;line-height:1.6}
code{color:#7dd3fc} footer{text-align:center;color:#94a3b8;padding:24px}
@media(max-width:700px){.table-wrap{overflow-x:auto}header h1{font-size:27px}}
"""


def bars(series: pd.Series, maximum: float = 100) -> str:
    rows = ""
    for label, value in series.items():
        width = max(0, min(100, float(value) / maximum * 100)) if maximum else 0
        rows += (f'<div class="bar-row"><span>{html.escape(str(label))}</span>'
                 f'<div class="bar"><div class="fill" style="width:{width:.1f}%"></div></div>'
                 f'<strong>{float(value):.1f}</strong></div>')
    return rows


def render_page(search="", grade="All", prediction=None, message="") -> bytes:
    df = load_data()
    stats = analyse(df)

    # pandas filtering for the search box and grade dropdown.
    shown = df.copy()
    if search:
        shown = shown[shown["Name"].str.contains(search, case=False, na=False)]
    if grade != "All":
        shown = shown[shown["Grade"] == grade]
    shown = shown.sort_values("Average", ascending=False)

    table_rows = ""
    for rank, (_, row) in enumerate(shown.iterrows(), start=1):
        table_rows += (
            f"<tr><td>{rank}</td><td>{html.escape(str(row['Name']))}</td>"
            f"<td>{row['Attendance_Percent']:.0f}%</td><td>{row['Study_Hours']:.0f}</td>"
            f"<td>{row['Programming']:.0f}</td><td>{row['Mathematics']:.0f}</td>"
            f"<td>{row['English']:.0f}</td><td>{row['AI_Basics']:.0f}</td>"
            f"<td><strong>{row['Average']:.2f}</strong></td>"
            f'<td><span class="badge">{row["Grade"]}</span></td><td>{row["Result"]}</td></tr>'
        )
    if not table_rows:
        table_rows = '<tr><td colspan="11">No student found.</td></tr>'

    top_rows = "".join(
        f"<tr><td>{i}</td><td>{html.escape(str(r['Name']))}</td>"
        f"<td>{r['Average']:.2f}</td><td>{r['Grade']}</td></tr>"
        for i, (_, r) in enumerate(stats["top_students"].iterrows(), start=1)
    )
    grade_options = "".join(
        f'<option {"selected" if grade == g else ""}>{g}</option>'
        for g in ["All", "A", "B", "C", "D", "F"]
    )
    prediction_html = ""
    if prediction is not None:
        prediction_html = (
            f'<div class="prediction">Predicted Average: <strong>{prediction}%</strong>'
            f' &nbsp;|&nbsp; Expected Grade: <strong>{grade_for(prediction)}</strong></div>'
        )
    notice = f'<div class="notice">{html.escape(message)}</div>' if message else ""

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Student Performance Analyzer</title><style>{CSS}</style></head>
<body>
<header>
  <h1>AI Student Performance Analyzer &amp; Predictor</h1>
  <p>Programming for AI Project &bull; Python + NumPy + pandas</p>
  <p>Ahsan Malik &bull; BSAI 3rd Semester &bull; The Islamia University of Bahawalpur</p>
</header>
<main>
  {notice}
  <section class="cards">
    <div class="card"><span>Total Students</span><strong>{stats['total_students']}</strong></div>
    <div class="card"><span>Class Average</span><strong>{stats['class_average']}%</strong></div>
    <div class="card"><span>Median</span><strong>{stats['median']}%</strong></div>
    <div class="card"><span>Std. Deviation</span><strong>{stats['std_dev']}</strong></div>
    <div class="card"><span>Highest</span><strong>{stats['highest']}%</strong></div>
    <div class="card"><span>Pass Percentage</span><strong>{stats['pass_percent']}%</strong></div>
  </section>

  <section class="grid">
    <div class="panel"><h2>Subject-wise Average</h2>{bars(stats['subject_averages'])}
      <p class="small">Calculated with pandas <code>DataFrame.mean()</code>.</p></div>
    <div class="panel"><h2>Grade Distribution</h2>
      {bars(stats['grade_counts'], maximum=max(stats['grade_counts'].max(), 1))}
      <p class="small">Grades are assigned with NumPy <code>np.select()</code>.</p></div>
    <div class="panel"><h2>Top 5 Students</h2>
      <table><tr><th>#</th><th>Name</th><th>Average</th><th>Grade</th></tr>{top_rows}</table></div>
    <div class="panel"><h2>Key Insights</h2>
      <p class="small">Study hours correlation with average:
        <strong>{stats['study_correlation']}</strong><br>
        Attendance correlation with average:
        <strong>{stats['attendance_correlation']}</strong><br><br>
        Correlation is calculated with NumPy <code>np.corrcoef()</code>. A value
        close to 1 means a strong positive relationship.</p></div>
  </section>

  <section class="grid">
    <div class="panel"><h2>Predict Student Performance</h2>
      <p class="small">Linear regression implemented with NumPy
      <code>np.linalg.lstsq()</code>.</p>
      <form method="post" action="/predict">
        <label>Attendance (%)<input name="attendance" type="number" min="0" max="100" required></label>
        <label>Daily Study Hours<input name="study_hours" type="number" min="0" max="24" step="0.5" required></label>
        <button type="submit">Predict Result</button>
      </form><br>{prediction_html}</div>

    <div class="panel"><h2>Add New Student</h2>
      <form method="post" action="/add">
        <label>Name<input name="name" required></label>
        <label>Attendance (%)<input name="attendance" type="number" min="0" max="100" required></label>
        <label>Daily Study Hours<input name="study_hours" type="number" min="0" max="24" step="0.5" required></label>
        <label>Programming Marks<input name="programming" type="number" min="0" max="100" required></label>
        <label>Mathematics Marks<input name="mathematics" type="number" min="0" max="100" required></label>
        <label>English Marks<input name="english" type="number" min="0" max="100" required></label>
        <label>AI Basics Marks<input name="ai_basics" type="number" min="0" max="100" required></label>
        <button type="submit">Add Student</button>
      </form></div>
  </section>

  <section class="panel"><h2>Student Records</h2>
    <form method="get" action="/">
      <label>Search by name<input name="search" value="{html.escape(search)}" placeholder="e.g. Ayesha"></label>
      <label>Filter by grade<select name="grade">{grade_options}</select></label>
      <button type="submit">Search / Filter</button>
    </form><br>
    <div class="table-wrap"><table>
      <tr><th>Rank</th><th>Name</th><th>Attendance</th><th>Study Hrs</th>
      <th>Programming</th><th>Maths</th><th>English</th><th>AI Basics</th>
      <th>Average</th><th>Grade</th><th>Result</th></tr>{table_rows}
    </table></div><br>
    <a class="button" href="/download">Download Analysis Report (CSV)</a>
  </section>

  <section class="panel"><h2>Libraries Kahan Use Hui Hain?</h2>
    <p class="small"><strong>pandas:</strong> <code>read_csv()</code> data load karne ke liye,
    <code>drop_duplicates()</code> aur <code>fillna()</code> data cleaning ke liye,
    <code>sort_values()</code>, filtering, <code>value_counts()</code> aur
    <code>to_csv()</code> report download ke liye.<br><br>
    <strong>NumPy:</strong> <code>np.mean()</code>, <code>np.median()</code>,
    <code>np.std()</code>, <code>np.max()</code>, <code>np.clip()</code>,
    <code>np.select()</code>, <code>np.where()</code>, <code>np.corrcoef()</code>
    aur prediction ke liye <code>np.linalg.lstsq()</code>.</p>
  </section>
</main>
<footer>Built with Python, NumPy and pandas</footer>
</body></html>"""
    return page.encode("utf-8")


# ---------------------------------------------------------------------------
# 5) SERVER ROUTES
# ---------------------------------------------------------------------------
class ProjectHandler(BaseHTTPRequestHandler):
    def send_html(self, content: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/":
            self.send_html(render_page(
                search=query.get("search", [""])[0],
                grade=query.get("grade", ["All"])[0],
            ))
        elif parsed.path == "/download":
            report = load_data().to_csv(index=False).encode("utf-8")  # pandas export
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Disposition",
                             "attachment; filename=student_analysis_report.csv")
            self.send_header("Content-Length", str(len(report)))
            self.end_headers()
            self.wfile.write(report)
        else:
            self.send_error(404, "Page not found")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        form = parse_qs(self.rfile.read(length).decode("utf-8"))
        value = lambda key: form.get(key, [""])[0].strip()
        try:
            if self.path == "/predict":
                prediction = predict_average(
                    load_data(), float(value("attendance")), float(value("study_hours")))
                self.send_html(render_page(prediction=prediction))
            elif self.path == "/add":
                raw = pd.read_csv(DATA_FILE)
                new_student = {
                    "Student_ID": int(raw["Student_ID"].max()) + 1,
                    "Name": value("name"),
                    "Attendance_Percent": float(value("attendance")),
                    "Study_Hours": float(value("study_hours")),
                    "Programming": float(value("programming")),
                    "Mathematics": float(value("mathematics")),
                    "English": float(value("english")),
                    "AI_Basics": float(value("ai_basics")),
                }
                if not new_student["Name"]:
                    raise ValueError("Name is required")
                raw = pd.concat([raw, pd.DataFrame([new_student])], ignore_index=True)
                raw.to_csv(DATA_FILE, index=False)  # pandas: save updated CSV
                self.send_html(render_page(message="Student successfully added."))
            else:
                self.send_error(404, "Page not found")
        except (ValueError, KeyError) as error:
            self.send_html(render_page(message=f"Error: {error}"))

    def log_message(self, format, *args):
        pass  # Keep the terminal clean during presentation.


if __name__ == "__main__":
    server = ThreadingHTTPServer(("localhost", 8000), ProjectHandler)
    print("Website running at http://localhost:8000")
    print("Press Ctrl+C to stop.")
    server.serve_forever()
