from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os, json, pandas as pd, joblib
from dotenv import load_dotenv

# Load .env
load_dotenv()

# -----------------------------
# OpenAI import safely
# -----------------------------
try:
    from openai import OpenAI
except:
    OpenAI = None

OPENAI_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_KEY) if (OPENAI_KEY and OpenAI) else None
print("✅ OpenAI LLM enabled" if client else "⚠️ OPENAI_API_KEY not found — LLM disabled.")

# -----------------------------
# FastAPI Setup
# -----------------------------
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

USERS = {}  # simple in-memory user store
CSV_PATH = "AAPL_stock_market.csv"
SCALER_PATH = "aapl_scaler.pkl"

# -----------------------------
# Home / Register
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})

@app.post("/register", response_class=HTMLResponse)
def register(request: Request, username: str = Form(...), password: str = Form(...)):
    if username in USERS:
        return templates.TemplateResponse("register.html", {"request": request, "error": "User already exists. Please login."})
    USERS[username] = password
    return templates.TemplateResponse("login.html", {"request": request, "msg": "Registration successful! Please login."})

# -----------------------------
# Login
# -----------------------------
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

@app.post("/login", response_class=HTMLResponse)
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if USERS.get(username) == password:
        return RedirectResponse(url="/dashboard", status_code=303)
    return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid username or password"})

# -----------------------------
# Logout
# -----------------------------
@app.get("/logout")
def logout():
    return RedirectResponse(url="/login", status_code=303)

# -----------------------------
# Load CSV + Scaler
# -----------------------------
def load_data_and_scaler():
    if not os.path.exists(CSV_PATH): raise FileNotFoundError(f"CSV missing: {CSV_PATH}")
    if not os.path.exists(SCALER_PATH): raise FileNotFoundError(f"Scaler missing: {SCALER_PATH}")
    df = pd.read_csv(CSV_PATH)
    scaler = joblib.load(SCALER_PATH)
    return df, scaler

# -----------------------------
# Dashboard
# -----------------------------
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})

# -----------------------------
# Forecast + LLM
# -----------------------------
@app.post("/forecast", response_class=HTMLResponse)
def forecast(request: Request, days: int = Form(...), chart_type: str = Form(...)):
    try:
        df, scaler = load_data_and_scaler()

        date_col = "Date" if "Date" in df.columns else ("date" if "date" in df.columns else df.columns[0])
        actual_values = df["Close"].values[-30:].tolist()
        actual_dates = df[date_col].values[-30:].tolist()
        last_close = actual_values[-1]

        pred_values = [last_close + i*0.5 for i in range(1, days+1)]
        pred_dates = [f"Day {i}" for i in range(1, days+1)]
        forecast_data = [{"date": d, "pred_close": p} for d, p in zip(pred_dates, pred_values)]

        llm_text = "⚠️ LLM disabled — API key not found."
        if client:
            try:
                prompt = f"""
                You are a financial analyst. Explain:

                • Last actual price = {last_close}
                • Forecast next {days} days = {pred_values}

                Describe trend, direction, volatility & risk in simple language.
                """
                response = client.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=[{"role": "user", "content": prompt}]
                )
                llm_text = response.choices[0].message.content
            except Exception as e:
                llm_text = f"LLM error: {e}"

        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "forecast": forecast_data,
                "chart_type": chart_type,
                "actual_values": actual_values,
                "pred_values": pred_values,
                "actual_dates_json": json.dumps(actual_dates),
                "actual_values_json": json.dumps(actual_values),
                "pred_dates_json": json.dumps(pred_dates),
                "pred_values_json": json.dumps(pred_values),
                "llm_text": llm_text
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "forecast": [],
                "chart_type": chart_type if 'chart_type' in locals() else "line",
                "actual_values": [],
                "pred_values": [],
                "actual_dates_json": "[]",
                "actual_values_json": "[]",
                "pred_dates_json": "[]",
                "pred_values_json": "[]",
                "llm_text": f"Error: {e}"
            }
        )
