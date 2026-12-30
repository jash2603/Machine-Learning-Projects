import joblib
import pandas as pd
from fastapi import FastAPI, Request, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pandas.tseries.holiday import USFederalHolidayCalendar
import uvicorn

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model and preprocessor
pre = joblib.load("FlightDelay_pipeline.joblib")
model = joblib.load("FlightDelay_model.joblib")

# Airport codes used for the suggestions in the form (optional: airports.csv in the same folder)
try:
    airports = sorted(pd.read_csv("airports.csv")["IATA_CODE"].astype(str).tolist())
except Exception:
    airports = []


def to_float(value, default=0.0):
    # Empty or missing form fields become the default value
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clip(value, low, high):
    # Cap extreme values the same way as in training
    return max(low, min(high, value))


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request, "airports": airports}
    )


@app.post("/predict")
async def predict(
    request: Request,

    # Flight details
    Airline: str = Form(...),
    Origin: str = Form(...),
    Destination: str = Form(...),
    Flight_Date: str = Form(...),
    Dep_Time: str = Form(...),
    Arr_Time: str = Form(...),
    Distance: float = Form(...),

    # Aircraft's previous flight (status 60 minutes before departure)
    Prev_Status: str = Form(...),
    Turnaround: str = Form(""),
    Prev_Arr_Delay: str = Form(""),
    Prev_Dep_Delay: str = Form(""),

    # Alert cutoff
    Cutoff: float = Form(0.5)
):
    try:
        # Features that come from the date and the times
        date = pd.Timestamp(Flight_Date)
        holidays = USFederalHolidayCalendar().holidays(start=f"{date.year}-01-01", end=f"{date.year}-12-31")
        is_holiday_period = int(any(abs((date - h).days) <= 1 for h in holidays))
        dep_hour = int(Dep_Time.split(":")[0])
        arr_hour = int(Arr_Time.split(":")[0])

        turn = to_float(Turnaround, 55.0)
        arr_delay = to_float(Prev_Arr_Delay)
        dep_delay = to_float(Prev_Dep_Delay)

        # Aircraft features (same rules as in the notebook)
        prev_landed, prev_departed, not_dep_late, slack_known = 0, 0, 0, 0
        prev_connects = 1
        prev_delay, prev_dep_delay = 0.0, 0.0
        slack, turnaround = 600.0, 1440.0

        if Prev_Status == "landed":            # previous flight has landed
            prev_landed, prev_departed, slack_known = 1, 1, 1
            prev_delay = clip(arr_delay, -30, 300)
            prev_dep_delay = clip(dep_delay, -30, 300)
            turnaround = min(turn, 1440)
            slack = clip(turn - arr_delay, -300, 600)
        elif Prev_Status == "air":             # taken off, still in the air
            prev_departed, slack_known = 1, 1
            prev_dep_delay = clip(dep_delay, -30, 300)
            turnaround = min(turn, 1440)
            slack = clip(turn - dep_delay, -300, 600)
        elif Prev_Status == "late":            # due to leave but has not departed
            not_dep_late = 1
            turnaround = min(turn, 1440)
        elif Prev_Status == "notdue":          # not yet due to leave
            turnaround = min(turn, 1440)
        else:                                  # no usable previous flight
            prev_connects = 0

        # Prepare input features as a dataframe with the same column names used in training
        xnew = pd.DataFrame({
            'month': [str(date.month)],
            'day_of_week': [str(date.isoweekday())],
            'airline': [Airline],
            'origin_airport': [Origin.strip().upper()],
            'destination_airport': [Destination.strip().upper()],
            'distance': [Distance],
            'dep_hour': [str(dep_hour)],
            'arr_hour': [str(arr_hour)],
            'is_holiday_period': [is_holiday_period],
            'prev_landed_60': [prev_landed],
            'prev_delay_60': [prev_delay],
            'prev_connects': [prev_connects],
            'turnaround_sched': [turnaround],
            'prev_departed_60': [prev_departed],
            'prev_not_departed_late': [not_dep_late],
            'prev_dep_delay': [prev_dep_delay],
            'slack_known': [slack_known],
            'slack_min': [slack]
        })
        # Keep the columns in the same order as in training
        xnew = xnew[list(pre.feature_names_in_)]

        # Apply preprocessing
        xpre = pre.transform(xnew)

        # Predict the probability of delay
        prob = float(model.predict_proba(xpre)[0, 1])

        # Convert prediction into readable output
        if prob >= Cutoff:
            res_op = 'Flight is likely to be Delayed (15 or more minutes late)'
            res_class = 'delayed'
        else:
            res_op = 'Flight is likely to arrive On Time'
            res_class = 'ontime'

        extra = {
            "prediction_text": res_op,
            "probability_text": f"Probability of delay: {prob:.1%}",
            "result_class": res_class,
            "prob_pct": round(prob * 100, 1)
        }
    except Exception:
        extra = {"error_text": "Please check the inputs and try again."}

    # Return results
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request, "airports": airports, **extra}
    )


if __name__ == "__main__":
    uvicorn.run("main:app")
    # http://127.0.0.1:8000