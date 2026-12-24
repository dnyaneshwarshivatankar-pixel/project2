import base64, io, os, secrets, sqlite3, time
from functools import wraps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "db.sqlite")
TEMPLATES = ["index", "login", "register", "dashboard", "add_loan", "view_loans", "prediction", "chatbot", "about"]
missing = [t + ".html" for t in TEMPLATES if not os.path.isfile(os.path.join(BASE, "templates", t + ".html"))]
if missing:
    raise SystemExit("Missing files in the templates folder: " + ", ".join(missing))
app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
                  SESSION_COOKIE_SAMESITE="Lax")
EMPLOYMENT = {"Unemployed": 0, "Self-Employed": 1, "Salaried": 2}
FIELDS = {"income": ("Annual income", 0, 100_000_000), "age": ("Age", 18, 75),
          "credit_score": ("Credit score", 300, 900), "loan_amount": ("Loan amount", 1000, 100_000_000)}

# ---------- Machine learning (synthetic, reproducible dataset) ----------
def train_model():
    r, n = np.random.default_rng(42), 3000
    income = r.integers(100_000, 3_000_000, n)
    age = r.integers(18, 76, n)
    credit = r.integers(300, 901, n)
    emp = r.choice([0, 1, 2], n, p=[.12, .28, .60])
    loan = (income * r.uniform(.2, 8, n)).astype(int)
    y = ((credit >= 650) & (loan <= income * 4) & (emp > 0) & (age >= 21) & (age <= 65)) | \
        ((credit >= 750) & (loan <= income * 5) & (emp > 0))
    y = np.where(r.random(n) < .04, ~y, y).astype(int)   # 4% noise
    # loan-to-income ratio helps the tree learn affordability
    X = np.column_stack([income, age, credit, loan, emp, loan / income])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=42).fit(Xtr, ytr)
    pred = model.predict(Xte)
    fig, ax = plt.subplots(figsize=(26, 11))
    plot_tree(model, max_depth=3, filled=True, rounded=True, fontsize=10, ax=ax,
              class_names=["Rejected", "Approved"],
              feature_names=["Income", "Age", "Credit score", "Loan amount", "Employment", "Loan/Income"])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=90)
    plt.close(fig)
    return model, {"accuracy": round(accuracy_score(yte, pred) * 100, 2),
                   "cm": confusion_matrix(yte, pred).tolist(),
                   "tree": base64.b64encode(buf.getvalue()).decode()}

MODEL, METRICS = train_model()

def predict(d):
    row = [d["income"], d["age"], d["credit_score"], d["loan_amount"],
           EMPLOYMENT[d["employment"]], d["loan_amount"] / max(d["income"], 1)]
    p = MODEL.predict_proba([row])[0]
    return ("Approved" if p[1] > p[0] else "Rejected"), round(float(max(p)) * 100, 1)

# ---------- Database ----------
def backup_old_db():
    """Set aside a db.sqlite whose tables do not match this app."""
    expected = {"users": {"id", "username", "password"},
                "applicants": {"id", "user_id", "name", "income", "age", "credit_score", "loan_amount",
                               "employment", "status", "confidence", "created"}}
    con = sqlite3.connect(DB)
    try:
        found = {t: {r[1] for r in con.execute(f"PRAGMA table_info({t})")} for t in expected}
        bad = any(found[t] and found[t] != expected[t] for t in expected)
    except sqlite3.DatabaseError:
        bad = True
    finally:
        con.close()
    if bad:
        backup = f"{DB}.{int(time.time())}.bak"
        os.replace(DB, backup)
        print("Old database did not match and was saved as", backup)

def init_db():
    backup_old_db()
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL COLLATE NOCASE,
        password TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS applicants(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
        name TEXT NOT NULL, income REAL, age INTEGER, credit_score INTEGER, loan_amount REAL,
        employment TEXT, status TEXT, confidence REAL, created TEXT DEFAULT CURRENT_TIMESTAMP);
    """)
    con.close()

def query(sql, args=()):
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    cur = g.db.execute(sql, args)
    rows = cur.fetchall()
    g.db.commit()
    return cur.lastrowid if sql.startswith("INSERT") else rows

@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.db.close()

init_db()

# ---------- Security ----------
@app.before_request
def csrf_check():
    if request.method == "POST":
        sent = request.form.get("csrf") or request.headers.get("X-CSRF", "")
        if not secrets.compare_digest(sent.encode(), session.get("csrf", "").encode()) or not sent:
            abort(400, "Your session expired. Reload the page and try again.")

@app.context_processor
def inject():
    session.setdefault("csrf", secrets.token_hex(16))
    return {"csrf": session["csrf"], "employment_options": list(EMPLOYMENT)}

def login_required(view):
    @wraps(view)
    def wrapper(*a, **k):
        if "uid" not in session:
            flash("Please log in first.", "warning")
            return redirect(url_for("login"))
        return view(*a, **k)
    return wrapper

# ---------- Public pages and authentication ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        u, p = request.form.get("username", "").strip(), request.form.get("password", "")
        if not (3 <= len(u) <= 30 and u.isalnum()):
            flash("Username must be 3-30 letters or numbers.", "danger")
        elif len(p) < 8:
            flash("Password must have at least 8 characters.", "danger")
        elif p != request.form.get("confirm"):
            flash("Passwords do not match.", "danger")
        else:
            try:
                query("INSERT INTO users(username,password) VALUES(?,?)",
                      (u, generate_password_hash(p, method="pbkdf2:sha256")))
                flash("Account created. You can log in now.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is taken.", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        rows = query("SELECT * FROM users WHERE username=?", (request.form.get("username", "").strip(),))
        if rows and check_password_hash(rows[0]["password"], request.form.get("password", "")):
            session.clear()
            session.update(uid=rows[0]["id"], username=rows[0]["username"])
            return redirect(url_for("dashboard"))
        flash("Wrong username or password.", "danger")
    return render_template("login.html")

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have logged out.", "success")
    return redirect(url_for("index"))

# ---------- Dashboard and CRUD ----------
@app.route("/dashboard")
@login_required
def dashboard():
    rows = query("SELECT * FROM applicants WHERE user_id=?", (session["uid"],))
    total = len(rows)
    approved = sum(r["status"] == "Approved" for r in rows)
    by_job = {s: [sum(r["employment"] == e and r["status"] == s for r in rows) for e in EMPLOYMENT]
              for s in ("Approved", "Rejected")}
    stats = {"total": total, "approved": approved, "rejected": total - approved,
             "rate": round(approved / total * 100, 1) if total else 0,
             "credit": round(sum(r["credit_score"] for r in rows) / total) if total else 0}
    return render_template("dashboard.html", s=stats, by_job=by_job, m=METRICS)

def get_applicant(aid):
    rows = query("SELECT * FROM applicants WHERE id=? AND user_id=?", (aid, session["uid"]))
    if not rows:
        abort(404, "Applicant not found.")
    return rows[0]

def read_form():
    errors, d = [], {"name": request.form.get("name", "").strip(),
                     "employment": request.form.get("employment", "")}
    if not 2 <= len(d["name"]) <= 80:
        errors.append("Name must be 2-80 characters.")
    for key, (label, lo, hi) in FIELDS.items():
        try:
            cast = int if key in ("age", "credit_score") else float
            d[key] = cast(request.form.get(key, ""))
            if not lo <= d[key] <= hi:
                raise ValueError
        except ValueError:
            errors.append(f"{label} must be a number from {lo:,} to {hi:,}.")
    if d["employment"] not in EMPLOYMENT:
        errors.append("Choose an employment status.")
    return d, errors

@app.route("/add", methods=["GET", "POST"])
@app.route("/edit/<int:aid>", methods=["GET", "POST"])
@login_required
def add_loan(aid=None):
    data = dict(get_applicant(aid)) if aid else {}
    if request.method == "POST":
        d, errors = read_form()
        if errors:
            for e in errors:
                flash(e, "danger")
            data = request.form
        else:
            status, conf = predict(d)
            vals = [d[k] for k in ("name", "income", "age", "credit_score", "loan_amount", "employment")]
            if aid:
                query("UPDATE applicants SET name=?,income=?,age=?,credit_score=?,loan_amount=?,employment=?,"
                      "status=?,confidence=? WHERE id=? AND user_id=?", (*vals, status, conf, aid, session["uid"]))
            else:
                aid = query("INSERT INTO applicants(name,income,age,credit_score,loan_amount,employment,"
                            "status,confidence,user_id) VALUES(?,?,?,?,?,?,?,?,?)",
                            (*vals, status, conf, session["uid"]))
            return redirect(url_for("prediction", aid=aid))
    return render_template("add_loan.html", d=data, editing=aid, fields=FIELDS)

@app.route("/applicants")
@login_required
def view_loans():
    q, status, job = (request.args.get(k, "").strip() for k in ("q", "status", "employment"))
    sql, args = "SELECT * FROM applicants WHERE user_id=?", [session["uid"]]
    if q:
        sql, args = sql + " AND instr(lower(name), lower(?)) > 0", args + [q]
    if status:
        sql, args = sql + " AND status=?", args + [status]
    if job:
        sql, args = sql + " AND employment=?", args + [job]
    return render_template("view_loans.html", rows=query(sql + " ORDER BY id DESC", args),
                           q=q, status=status, job=job)

@app.route("/delete/<int:aid>", methods=["POST"])
@login_required
def delete(aid):
    get_applicant(aid)
    query("DELETE FROM applicants WHERE id=? AND user_id=?", (aid, session["uid"]))
    flash("Applicant deleted.", "success")
    return redirect(url_for("view_loans"))

@app.route("/prediction/<int:aid>")
@login_required
def prediction(aid):
    return render_template("prediction.html", a=get_applicant(aid), m=METRICS)

# ---------- Chatbot ----------
ANSWERS = [
    (("credit", "cibil", "score"), "A credit score (300-900) reflects how reliably you repay. 750+ is strong and 650+ is fair. Pay on time and keep card usage low."),
    (("predict", "model", "tree", "accura", "work"), "A Decision Tree asks yes/no questions about income, age, credit score, loan amount and employment until it reaches Approved or Rejected. It is an estimate, not a lender's decision."),
    (("reject", "improve", "chance"), "To improve your chances: raise your credit score, request a smaller loan, show steady income and clear existing debts."),
    (("edit", "update", "delete", "search", "filter", "view"), "Open Applicants to search, filter, edit or delete records."),
    (("add", "apply", "application", "new"), "Log in, choose Add applicant, fill in all fields and select Save and predict."),
    (("document", "need", "require", "eligib"), "Lenders usually ask for ID, address proof, income proof and bank statements. This app needs income, age (18-75), credit score, loan amount and employment status."),
    (("register", "login", "account", "password"), "Use Register to create an account, then Log in to reach the dashboard."),
    (("hello", "hi", "hey"), "Hello! Ask me about loan applications, credit scores or how to use this app."),
]

@app.route("/chatbot", methods=["GET", "POST"])
@login_required
def chatbot():
    if request.method == "GET":
        return render_template("chatbot.html")
    body = request.get_json(silent=True)
    text = str(body.get("message", "") if isinstance(body, dict) else "")[:300].lower()
    words = "".join(c if c.isalnum() else " " for c in text).split()
    for keys, answer in ANSWERS:
        if any(w == k or (len(k) > 3 and w.startswith(k)) for w in words for k in keys):
            return jsonify(reply=answer)
    return jsonify(reply="I can help with credit scores, predictions, documents, improving approval chances and using this app.")

@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(500)
def handle_error(e):
    cause = getattr(e, "original_exception", None)
    if cause:  # shown for local debugging; remove before hosting publicly
        e.description = f"{type(cause).__name__}: {cause}"
    try:
        return render_template("index.html", error=e), e.code
    except Exception as broken:
        return f"{e.description} | index.html also failed: {broken}", 500, {"Content-Type": "text/plain"}

if __name__ == "__main__":
    app.run(debug=False)