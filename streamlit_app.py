"""
streamlit_app.py
----------------
Simple Streamlit dashboard for the Sales Forecasting System.
Calls the FastAPI backend at http://localhost:8000

Run
---
    streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

API_URL = "http://localhost:8000"

# US state name to abbreviation map
STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}

st.set_page_config(
    page_title="Sales Forecasting",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .metric-box {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 4px 0;
        border-left: 4px solid #0066cc;
    }
    .best-box { background: #e8f5e9; border-left: 4px solid #2e7d32; }
    .metric-label { font-size: 13px; color: #666; margin: 0; }
    .metric-value { font-size: 16px; font-weight: 600; color: #111; margin: 2px 0; }
    .best-badge {
        background: #2e7d32; color: white;
        font-size: 11px; padding: 2px 8px;
        border-radius: 10px; margin-left: 6px;
    }
    .selected-state {
        font-size: 22px; font-weight: 700;
        color: #0066cc; margin: 0;
    }
</style>
""", unsafe_allow_html=True)


# -- Helpers -------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_states():
    try:
        r = requests.get(f"{API_URL}/states", timeout=5)
        return r.json()["states"]
    except Exception:
        return []


def run_forecast(state, horizon, skip_lstm):
    r = requests.post(
        f"{API_URL}/forecast/{state}",
        params={"horizon": horizon, "skip_lstm": skip_lstm},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()


def make_us_map(states, selected_state):
    """Choropleth US map -- click a state to select it."""
    abbrs   = [STATE_ABBR.get(s, "") for s in states]
    colors  = [1 if s == selected_state else 0 for s in states]

    fig = go.Figure(go.Choropleth(
        locations=abbrs,
        z=colors,
        locationmode="USA-states",
        colorscale=[[0, "#d0e8ff"], [1, "#0066cc"]],
        showscale=False,
        marker_line_color="white",
        marker_line_width=1.5,
        text=states,
        hovertemplate="<b>%{text}</b><extra>Click to select</extra>",
        customdata=states,
    ))
    fig.update_layout(
        geo=dict(
            scope="usa",
            showlakes=False,
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(t=10, b=0, l=0, r=0),
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_forecast_chart(forecast_data, state):
    dates  = [f["date"] for f in forecast_data]
    values = [f["predicted_sales"] for f in forecast_data]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=values,
        mode="lines+markers",
        line=dict(color="#0066cc", width=2.5),
        marker=dict(size=8, color="#0066cc"),
        fill="tozeroy",
        fillcolor="rgba(0,102,204,0.08)",
        name="Forecast",
        hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"8-Week Sales Forecast  --  {state}",
        xaxis_title="Date",
        yaxis_title="Predicted Sales ($)",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=13),
        hovermode="x unified",
        margin=dict(t=50, b=40, l=80, r=20),
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0", tickformat="$,.0f"),
        height=340,
    )
    return fig


# -- Header --------------------------------------------------------------------
st.title("Sales Forecasting Dashboard")
st.caption("Multi-model weekly sales forecast  --  ARIMA | Prophet | XGBoost | LSTM")

try:
    health = requests.get(f"{API_URL}/", timeout=3).json()
    st.success("API connected  |  " + str(health.get("states_available", "?")) + " states available")
except Exception:
    st.error("Cannot connect to API. Run:   uvicorn api.main:app --port 8000")
    st.stop()

st.divider()

# -- Two-column layout ---------------------------------------------------------
col_map, col_controls = st.columns([2, 1])

states = get_states()
if not states:
    st.error("No states returned from API.")
    st.stop()

# -- Session state for selected state -----------------------------------------
if "selected_state" not in st.session_state:
    st.session_state.selected_state = "California"

# -- MAP column ----------------------------------------------------------------
with col_map:
    st.markdown("### Click a state on the map  --  or use the dropdown")

    map_fig = make_us_map(states, st.session_state.selected_state)
    map_click = st.plotly_chart(
        map_fig,
        use_container_width=True,
        on_select="rerun",
        key="us_map",
    )

    # Handle map click
    if map_click and map_click.get("selection") and map_click["selection"].get("points"):
        clicked_state = map_click["selection"]["points"][0].get("text")
        if clicked_state and clicked_state in states:
            st.session_state.selected_state = clicked_state

# -- Controls column -----------------------------------------------------------
with col_controls:
    st.markdown("### Settings")

    # Dropdown (synced with map)
    dropdown_state = st.selectbox(
        "State",
        states,
        index=states.index(st.session_state.selected_state)
              if st.session_state.selected_state in states else 0,
        key="dropdown_state",
    )
    # Sync dropdown -> session state
    if dropdown_state != st.session_state.selected_state:
        st.session_state.selected_state = dropdown_state
        st.rerun()

    st.markdown(
        f'<p class="selected-state">{st.session_state.selected_state}</p>',
        unsafe_allow_html=True
    )

    st.markdown("")
    horizon   = st.slider("Forecast weeks", 4, 16, 8)
    skip_lstm = st.toggle("Skip LSTM (faster)", value=True)

    st.markdown("")
    run_btn = st.button("Run Forecast", type="primary", use_container_width=True)

# -- Results -------------------------------------------------------------------
st.divider()

if run_btn:
    chosen = st.session_state.selected_state
    with st.spinner(f"Forecasting {chosen}..."):
        try:
            result = run_forecast(chosen, horizon, skip_lstm)
        except Exception as e:
            st.error(f"Forecast failed: {e}")
            st.stop()

    best = result["best_model"]
    st.success(f"Best model selected:  **{best}**  (lowest RMSE on 8-week hold-out)")

    # Chart + table side by side
    c1, c2 = st.columns([3, 2])

    with c1:
        st.plotly_chart(make_forecast_chart(result["forecast"], chosen),
                        use_container_width=True)

    with c2:
        st.subheader("Forecast Table")
        fc_df = pd.DataFrame(result["forecast"])
        fc_df.columns = ["Date", "Predicted Sales"]
        fc_df["Predicted Sales"] = fc_df["Predicted Sales"].apply(lambda x: f"${x:,.2f}")
        st.dataframe(fc_df, use_container_width=True, hide_index=True)

    # Model comparison - native Streamlit (no HTML rendering issues)
    st.subheader("Model Comparison")
    all_metrics = result.get("all_metrics", {})
    if all_metrics:
        cols = st.columns(len(all_metrics))
        for col, (model, vals) in zip(cols, all_metrics.items()):
            is_best = model == best
            with col:
                label = model + (" -- BEST" if is_best else "")
                if is_best:
                    st.success(label)
                else:
                    st.info(label)
                st.metric("RMSE", "$" + "{:,.0f}".format(vals["rmse"]))
                st.metric("MAE",  "$" + "{:,.0f}".format(vals["mae"]))
                st.metric("MAPE", "{:.2f}%".format(vals["mape"]))
    else:
        # Fallback: show only best model metrics
        m = result["metrics"]
        st.metric("RMSE", "$" + "{:,.0f}".format(m["rmse"]))
        st.metric("MAPE", "{:.2f}%".format(m["mape"]))

    with st.expander("View raw API response (JSON)"):
        st.json(result)
