import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dss_engine import get_demo_data, get_random_data, run_decision_matrix, run_topsis

# ==========================================
# 1. Page Config & Custom CSS
# ==========================================
st.set_page_config(
    page_title="DecidePro | Intelligent DSS",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main {
        background-color: #f8fafc;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 1.8rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(59, 130, 246, 0.4);
    }
    .hero-banner h1 {
        color: white;
        margin: 0;
        font-size: 2rem;
        font-weight: 800;
    }
    .hero-banner p {
        color: #dbeafe;
        margin-top: 0.4rem;
        font-size: 1rem;
    }
    .winner-card {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        padding: 1.5rem;
        border-radius: 14px;
        color: white;
        box-shadow: 0 8px 20px -4px rgba(16, 185, 129, 0.35);
        margin-bottom: 1rem;
    }
    .winner-badge {
        background-color: rgba(255, 255, 255, 0.2);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .winner-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0.5rem 0 0.2rem 0;
    }
    .winner-sub {
        font-size: 0.95rem;
        color: #ecfdf5;
    }
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 2. Initialization Functions
# ==========================================
def clear_input_state():
    for k in list(st.session_state.keys()):
        if k.startswith(
            (
                "alt_input_",
                "crit_input_",
                "w_box_",
                "t_box_",
                "editor_",
                "num_alts_",
                "num_crits_",
            )
        ):
            del st.session_state[k]
    st.session_state.widget_v = st.session_state.get("widget_v", 0) + 1
    st.session_state.editor_v = st.session_state.get("editor_v", 0) + 1


def reset_to_blank(num_alts=3, num_crits=3):
    clear_input_state()
    alt_names = [f"Alternative {i+1}" for i in range(num_alts)]
    crit_names = [f"Criterion {j+1}" for j in range(num_crits)]
    data = {c: [0.0] * num_alts for c in crit_names}
    df = pd.DataFrame(data, index=alt_names)
    df.index.name = "Alternative"

    st.session_state.company_name = ""
    st.session_state.problem_desc = ""
    st.session_state.alt_names_list = alt_names
    st.session_state.crit_names_list = crit_names
    st.session_state.df = df
    st.session_state.weights = {c: round(1.0 / num_crits, 2) for c in crit_names}
    st.session_state.types = {c: "benefit" for c in crit_names}
    if "show_results" in st.session_state:
        del st.session_state["show_results"]


def load_novapay_demo():
    clear_input_state()
    df, weights, types = get_demo_data()
    st.session_state.company_name = "NovaPay (FinTech)"
    st.session_state.problem_desc = (
        "Migrating core digital payment servers and databases to the optimal cloud infrastructure provider "
        "balancing Monthly Cost, Migration Time, System Performance, and Security Compliance."
    )
    st.session_state.alt_names_list = list(df.index)
    st.session_state.crit_names_list = list(df.columns)
    st.session_state.df = df
    st.session_state.weights = weights
    st.session_state.types = types
    st.session_state.show_results = True


def load_random_scenario():
    clear_input_state()
    company, problem, df, weights, types = get_random_data(num_alts=4, num_crits=4)
    st.session_state.company_name = company
    st.session_state.problem_desc = problem
    st.session_state.alt_names_list = list(df.index)
    st.session_state.crit_names_list = list(df.columns)
    st.session_state.df = df
    st.session_state.weights = {c: max(0.05, float(w)) for c, w in weights.items()}
    st.session_state.types = types
    st.session_state.show_results = True


def compute_raw_dream_nightmare(df, criteria_types):
    raw_dream = {}
    raw_nightmare = {}
    for col in df.columns:
        if criteria_types.get(col, "benefit") == "benefit":
            raw_dream[col] = df[col].max()
            raw_nightmare[col] = df[col].min()
        else:
            raw_dream[col] = df[col].min()
            raw_nightmare[col] = df[col].max()
    raw_ideal_df = pd.DataFrame(
        [raw_dream, raw_nightmare],
        index=["Dream (A+) — Best Raw", "Nightmare (A-) — Worst Raw"],
    )
    raw_ideal_df.index.name = "Benchmark"
    return raw_ideal_df


def compute_sensitivity_data(df, base_weights, criteria_types, target_crit):
    total_base = sum(base_weights.values())
    norm_base = {c: w / total_base for c, w in base_weights.items()}
    other_crits = [c for c in df.columns if c != target_crit]
    other_sum = sum(norm_base[c] for c in other_crits)

    weight_steps = list(range(10, 55, 5))  # 10% to 50%
    rows = []
    for pct in weight_steps:
        w_target = pct / 100.0
        rem = 1.0 - w_target
        sim_weights = {target_crit: w_target}
        for c in other_crits:
            if other_sum > 0:
                sim_weights[c] = rem * (norm_base[c] / other_sum)
            else:
                sim_weights[c] = rem / len(other_crits)

        sim_res = run_topsis(df, sim_weights, criteria_types)["result"]
        for alt in df.index:
            rows.append(
                {
                    "Weight (%)": pct,
                    "Alternative": alt,
                    "Closeness C": float(sim_res.loc[alt, "C (Closeness)"]),
                }
            )
    return pd.DataFrame(rows), norm_base[target_crit] * 100.0


if "initialized" not in st.session_state:
    reset_to_blank(3, 3)
    st.session_state.initialized = True

v = st.session_state.get("widget_v", 0)

# ==========================================
# 3. Sidebar (Control Panel)
# ==========================================
with st.sidebar:
    st.title("🎛️ DSS Control Panel")
    st.markdown("Quickly test dynamic problems or load your team's case:")

    if st.button("🧹 Clear / New Blank Problem", use_container_width=True):
        reset_to_blank(3, 3)
        st.rerun()

    if st.button("🏢 Load NovaPay Team Case", type="primary", use_container_width=True):
        load_novapay_demo()
        st.rerun()

    if st.button("🎲 Generate Random Problem", use_container_width=True):
        load_random_scenario()
        st.rerun()

    st.divider()
    st.subheader("ℹ️ How It Works")
    st.info(
        "1. **Define Problem:** Enter company name, alternatives & criteria.\n"
        "2. **Input Data:** Set criteria weights & alternative values.\n"
        "3. **Apply Methods:** Compare **Weighted Decision Matrix** & **TOPSIS**.\n"
        "4. **Decide:** Analyze rankings, Dream ($A^+$) & Nightmare ($A^-$), and charts."
    )

# ==========================================
# 4. Hero Banner
# ==========================================
st.markdown(
    """
<div class="hero-banner">
    <h1>🎯 DecidePro — Multi-Criteria Decision Support System</h1>
    <p>Interactive DSS comparing <b>Weighted Decision Matrix</b> & <b>TOPSIS</b> on any business decision problem.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 5. Section A: Problem Definition
# ==========================================
with st.expander("📌 Section A: Problem Definition & Model Setup", expanded=True):
    col_a1, col_a2 = st.columns([1, 2])
    with col_a1:
        st.session_state.company_name = st.text_input(
            "🏢 Company / Organization Name",
            value=st.session_state.company_name,
            placeholder="e.g., NovaPay (FinTech)",
        )
    with col_a2:
        st.session_state.problem_desc = st.text_input(
            "📝 Business Problem to Solve",
            value=st.session_state.problem_desc,
            placeholder="e.g., Selecting the best cloud infrastructure provider...",
        )

    st.markdown("#### Configure Alternatives & Criteria")
    col_setup1, col_setup2 = st.columns(2)

    with col_setup1:
        num_alts = st.number_input(
            "Number of Alternatives",
            min_value=2,
            max_value=10,
            value=len(st.session_state.alt_names_list),
            step=1,
            key=f"num_alts_{v}",
        )
        new_alt_names = []
        for i in range(int(num_alts)):
            default_name = (
                st.session_state.alt_names_list[i]
                if i < len(st.session_state.alt_names_list)
                else f"Alternative {i+1}"
            )
            name = st.text_input(
                f"Alternative #{i+1} Name",
                value=default_name,
                key=f"alt_input_{v}_{i}",
            )
            new_alt_names.append(name if name.strip() else f"Alternative {i+1}")

    with col_setup2:
        num_crits = st.number_input(
            "Number of Criteria",
            min_value=2,
            max_value=10,
            value=len(st.session_state.crit_names_list),
            step=1,
            key=f"num_crits_{v}",
        )
        new_crit_names = []
        for j in range(int(num_crits)):
            default_cname = (
                st.session_state.crit_names_list[j]
                if j < len(st.session_state.crit_names_list)
                else f"Criterion {j+1}"
            )
            cname = st.text_input(
                f"Criterion #{j+1} Name (e.g., Cost, Quality, Time)",
                value=default_cname,
                key=f"crit_input_{v}_{j}",
            )
            new_crit_names.append(cname if cname.strip() else f"Criterion {j+1}")

    if st.button("✅ Apply Structure to Input Table", use_container_width=True):
        old_df = st.session_state.df
        updated_data = {}
        for j, cname in enumerate(new_crit_names):
            col_vals = []
            for i, aname in enumerate(new_alt_names):
                if aname in old_df.index and cname in old_df.columns:
                    col_vals.append(float(old_df.loc[aname, cname]))
                elif i < len(old_df.index) and j < len(old_df.columns):
                    col_vals.append(float(old_df.iloc[i, j]))
                else:
                    col_vals.append(0.0)
            updated_data[cname] = col_vals

        new_df = pd.DataFrame(updated_data, index=new_alt_names)
        new_df.index.name = "Alternative"

        updated_w = {}
        updated_t = {}
        for cname in new_crit_names:
            updated_w[cname] = st.session_state.weights.get(
                cname, round(1.0 / len(new_crit_names), 2)
            )
            updated_t[cname] = st.session_state.types.get(cname, "benefit")

        st.session_state.df = new_df
        st.session_state.weights = updated_w
        st.session_state.types = updated_t
        st.session_state.alt_names_list = new_alt_names
        st.session_state.crit_names_list = new_crit_names
        st.session_state.editor_v = st.session_state.get("editor_v", 0) + 1
        st.rerun()

# ==========================================
# 6. Section B: Data Input & Criteria Weights
# ==========================================
with st.expander("📊 Section B: Data Input & Criteria Weights", expanded=True):
    st.markdown(
        "**1️⃣ Set Criteria Weights & Direction (Benefit ↑ = Higher is better | Cost ↓ = Lower is better):**"
    )
    cols = st.columns(len(st.session_state.crit_names_list))
    current_weights = {}
    current_types = {}

    for idx, col_name in enumerate(st.session_state.crit_names_list):
        with cols[idx]:
            st.markdown(f"**{col_name}**")
            safe_w = min(
                1.0,
                max(0.01, float(st.session_state.weights.get(col_name, 0.25))),
            )
            w = st.number_input(
                "Weight",
                min_value=0.01,
                max_value=1.0,
                value=safe_w,
                step=0.05,
                key=f"w_box_{v}_{idx}_{col_name}",
            )
            t = st.selectbox(
                "Type",
                options=["benefit", "cost"],
                format_func=lambda x: "Benefit ↑" if x == "benefit" else "Cost ↓",
                index=0
                if st.session_state.types.get(col_name, "benefit") == "benefit"
                else 1,
                key=f"t_box_{v}_{idx}_{col_name}",
            )
            current_weights[col_name] = w
            current_types[col_name] = t

    st.session_state.weights = current_weights
    st.session_state.types = current_types

    weight_sum = sum(current_weights.values())
    if abs(weight_sum - 1.0) < 0.001:
        st.success(f"✅ Weights are balanced (Total = {weight_sum:.2f})")
    else:
        st.warning(
            f"⚠️ Total weights = {weight_sum:.2f} (System will automatically normalize weights to sum to 1.00)."
        )

    st.markdown(
        "**2️⃣ Enter Values for Each Alternative (Cost, Quality, Time, Risk, etc.):**"
    )
    edited_df = st.data_editor(
        st.session_state.df,
        key=f"editor_{st.session_state.get('editor_v', 0)}",
        use_container_width=True,
    )

    if not edited_df.isna().any().any() and (edited_df > 0).any().any():
        st.markdown(
            "**3️⃣ Instant Benchmark Preview (Before Normalization): Raw Dream ($A^+$) & Nightmare ($A^-$)**"
        )
        raw_ideal_preview = compute_raw_dream_nightmare(edited_df, current_types)
        st.dataframe(raw_ideal_preview, use_container_width=True)

# ==========================================
# 7. Section C: Apply Decision Techniques
# ==========================================
st.markdown("### ⚙️ Section C: Apply Decision Techniques")
col_c1, col_c2 = st.columns([3, 1])
with col_c1:
    selected_methods = st.multiselect(
        "Select Decision-Making Techniques to Compare:",
        options=["Weighted Decision Matrix", "TOPSIS"],
        default=["Weighted Decision Matrix", "TOPSIS"],
    )
with col_c2:
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🚀 Calculate & Rank", type="primary", use_container_width=True)

if run_btn:
    st.session_state.df = edited_df
    st.session_state.show_results = True

# ==========================================
# 8. Section D: Results & Recommendation
# ==========================================
if run_btn or "show_results" in st.session_state:
    if edited_df.isna().any().any() or (edited_df <= 0).any().any():
        st.error(
            "⚠️ Please enter values greater than 0 in all table cells before"
            " clicking Calculate (or use the sidebar buttons to load a case)."
        )
    elif not selected_methods:
        st.warning("⚠️ Please select at least one decision-making technique.")
    else:
        st.divider()
        company_title = (
            st.session_state.company_name.strip()
            if st.session_state.company_name.strip()
            else "Organization"
        )
        st.markdown(f"## 🏆 Section D: Results & Recommendation for {company_title}")
        if st.session_state.problem_desc.strip():
            st.caption(f"**Decision Context:** {st.session_state.problem_desc}")

        dm_res = (
            run_decision_matrix(edited_df, current_weights, current_types)
            if "Weighted Decision Matrix" in selected_methods
            else None
        )
        topsis_res = (
            run_topsis(edited_df, current_weights, current_types)
            if "TOPSIS" in selected_methods
            else None
        )

        # Winner Banner Cards
        win_cols = st.columns(len(selected_methods))
        col_idx = 0
        if dm_res:
            with win_cols[col_idx]:
                best_dm = dm_res["best"]
                score_dm = dm_res["result"].loc[best_dm, "Score"]
                st.markdown(
                    f"""
                <div class="winner-card">
                    <span class="winner-badge">Weighted Decision Matrix Winner</span>
                    <div class="winner-title">🥇 {best_dm}</div>
                    <div class="winner-sub">Weighted Score: <b>{score_dm:.4f}</b> (Highest overall linear score)</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            col_idx += 1

        if topsis_res:
            with win_cols[col_idx]:
                best_tp = topsis_res["best"]
                c_tp = topsis_res["result"].loc[best_tp, "C (Closeness)"]
                st.markdown(
                    f"""
                <div class="winner-card" style="background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);">
                    <span class="winner-badge">TOPSIS Winner</span>
                    <div class="winner-title">🥇 {best_tp}</div>
                    <div class="winner-sub">Closeness Coefficient (C): <b>{c_tp:.4f}</b> (Closest to Dream A+ & farthest from Nightmare A-)</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        # Tabs for Results, Visuals, Explanation & Math
        tab1, tab2, tab3 = st.tabs(
            ["📋 Rankings & Recommendations", "📈 Visual Charts", "🧮 Step-by-Step Math"]
        )

        with tab1:
            if topsis_res:
                st.markdown(
                    "#### 🌟 Step 1: TOPSIS Weighted Ideal Solutions — Dream ($A^+$) & Nightmare ($A^-$)"
                )
                ideal_df = pd.DataFrame(
                    [topsis_res["ideal_best"], topsis_res["ideal_worst"]],
                    index=["Dream (A+)", "Nightmare (A-)"],
                )
                ideal_df.index.name = "Solution"
                st.dataframe(
                    ideal_df.style.format("{:.4f}"), use_container_width=True
                )
                st.divider()

            r_cols = st.columns(len(selected_methods))
            c_i = 0
            if dm_res:
                with r_cols[c_i]:
                    st.subheader("1️⃣ Weighted Decision Matrix Ranking")
                    st.dataframe(dm_res["result"], use_container_width=True)
                    fig1 = px.bar(
                        dm_res["result"].reset_index(),
                        x="Alternative",
                        y="Score",
                        text="Score",
                        color="Alternative",
                        title="Decision Matrix Score Comparison",
                    )
                    fig1.update_traces(textposition="outside")
                    fig1.update_layout(
                        showlegend=False, yaxis=dict(range=[0, 1.1])
                    )
                    st.plotly_chart(fig1, use_container_width=True)
                c_i += 1

            if topsis_res:
                with r_cols[c_i]:
                    st.subheader("2️⃣ TOPSIS Distances & Final Ranking")
                    st.dataframe(topsis_res["result"], use_container_width=True)
                    fig2 = px.bar(
                        topsis_res["result"].reset_index(),
                        x="Alternative",
                        y="C (Closeness)",
                        text="C (Closeness)",
                        color="Alternative",
                        title="TOPSIS Closeness Coefficient (C)",
                    )
                    fig2.update_traces(textposition="outside")
                    fig2.update_layout(
                        showlegend=False, yaxis=dict(range=[0, 1.1])
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            if dm_res and topsis_res:
                st.subheader("🧠 Joint Analytical Recommendation & Comparison")
                if dm_res["best"] == topsis_res["best"]:
                    st.success(
                        f"**Unanimous Decision:** Both Weighted Decision Matrix and TOPSIS recommend **{dm_res['best']}** as the #1 choice."
                    )
                else:
                    st.info(
                        f"**Different Winners Explained:**\n"
                        f"- **Weighted Decision Matrix** favors **{dm_res['best']}** because linear addition allows a strong advantage in one criterion (such as low cost) to compensate for weaker scores in others.\n"
                        f"- **TOPSIS** favors **{topsis_res['best']}** because it measures Euclidean distance to the **Dream ($A^+$)** and **Nightmare ($A^-$)** solutions, penalizing sharp weaknesses on heavily weighted criteria."
                    )

        with tab2:
            # Individual graph for each alternative across all criteria
            st.subheader("📊 Individual Performance Graph per Alternative (Normalized 0–1)")
            norm_alt_df = pd.DataFrame(index=edited_df.index)
            for col in edited_df.columns:
                if current_types.get(col, "benefit") == "benefit":
                    norm_alt_df[col] = edited_df[col] / edited_df[col].max()
                else:
                    norm_alt_df[col] = edited_df[col].min() / edited_df[col]

            alt_list = list(norm_alt_df.index)
            palette = px.colors.qualitative.Set2
            for row_start in range(0, len(alt_list), 2):
                row_alts = alt_list[row_start : row_start + 2]
                alt_cols = st.columns(len(row_alts))
                for idx_in_row, alt_name in enumerate(row_alts):
                    with alt_cols[idx_in_row]:
                        alt_scores = norm_alt_df.loc[alt_name].round(3)
                        single_df = pd.DataFrame(
                            {
                                "Criterion": alt_scores.index,
                                "Normalized Score": alt_scores.values,
                            }
                        )
                        bar_color = palette[(row_start + idx_in_row) % len(palette)]
                        fig_single = px.bar(
                            single_df,
                            x="Criterion",
                            y="Normalized Score",
                            text="Normalized Score",
                            title=f"📌 {alt_name} — Criteria Breakdown",
                            color_discrete_sequence=[bar_color],
                        )
                        fig_single.update_traces(textposition="outside")
                        fig_single.update_layout(
                            showlegend=False,
                            yaxis=dict(range=[0, 1.15]),
                            xaxis_title="",
                        )
                        st.plotly_chart(fig_single, use_container_width=True)

            if dm_res:
                st.divider()
                st.subheader("🕸️ Multi-Criteria Profile Radar Chart (Normalized Performance)")
                norm_radar = dm_res["normalized"]
                fig_radar = go.Figure()
                for alt in norm_radar.index:
                    vals = list(norm_radar.loc[alt])
                    vals.append(vals[0])
                    cats = list(norm_radar.columns) + [norm_radar.columns[0]]
                    fig_radar.add_trace(
                        go.Scatterpolar(r=vals, theta=cats, fill="toself", name=alt)
                    )
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            if topsis_res:
                st.divider()
                st.subheader("📉 Sensitivity Analysis: How Closeness (C) Changes with Criterion Weight")
                sens_crit = st.selectbox(
                    "Select Criterion to Vary Weight (10% to 50%):",
                    options=list(edited_df.columns),
                    index=0,
                )
                sens_df, current_pct = compute_sensitivity_data(
                    edited_df, current_weights, current_types, sens_crit
                )
                fig_sens = px.line(
                    sens_df,
                    x="Weight (%)",
                    y="Closeness C",
                    color="Alternative",
                    markers=True,
                    title=f"How TOPSIS Closeness Coefficient (C) Changes with Weight of {sens_crit} (%)",
                )
                fig_sens.update_traces(line=dict(width=3), marker=dict(size=8))
                fig_sens.update_layout(
                    yaxis=dict(range=[0, 1.05]),
                    xaxis=dict(tickmode="linear", tick0=10, dtick=5),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="left", x=0),
                )
                if 10 <= current_pct <= 50:
                    fig_sens.add_vline(
                        x=current_pct,
                        line_dash="dash",
                        line_color="#ea580c",
                        annotation_text=f"Current Weight ≈ {current_pct:.0f}%",
                        annotation_position="top right",
                    )
                st.plotly_chart(fig_sens, use_container_width=True)

        with tab3:
            if dm_res:
                st.markdown("### 1️⃣ Weighted Decision Matrix Intermediate Tables")
                c_dm1, c_dm2 = st.columns(2)
                with c_dm1:
                    st.write("**Step 1: Linear Normalized Matrix (0 to 1)**")
                    st.dataframe(dm_res["normalized"], use_container_width=True)
                with c_dm2:
                    st.write("**Step 2: Weighted Matrix ($r_{ij} \\times w_j$)**")
                    st.dataframe(dm_res["weighted"], use_container_width=True)

            if topsis_res:
                st.markdown("### 2️⃣ TOPSIS Intermediate Tables (Following Lecture 7)")
                st.write("**Step 1: Raw Dream ($A^+$) & Nightmare ($A^-$) (Before Normalization)**")
                st.dataframe(
                    compute_raw_dream_nightmare(edited_df, current_types),
                    use_container_width=True,
                )
                c_tp1, c_tp2 = st.columns(2)
                with c_tp1:
                    st.write("**Step 2: Vector Normalized Matrix ($x_{ij} / \\sqrt{\\sum x_{ij}^2}$)**")
                    st.dataframe(topsis_res["normalized"], use_container_width=True)
                with c_tp2:
                    st.write("**Step 3: Weighted Normalized Matrix ($v_{ij} = w_j \\times r_{ij}$)**")
                    st.dataframe(topsis_res["weighted"], use_container_width=True)

                st.write("**Step 4: Weighted Ideal Best — Dream ($A^+$) & Ideal Worst — Nightmare ($A^-$)**")
                ideal_math_df = pd.DataFrame(
                    [topsis_res["ideal_best"], topsis_res["ideal_worst"]],
                    index=["Dream (A+)", "Nightmare (A-)"],
                )
                ideal_math_df.index.name = "Solution"
                st.dataframe(
                    ideal_math_df.style.format("{:.4f}"), use_container_width=True
                )

                st.write("**Step 5 & 6: Euclidean Distances ($S^+, S^-$) & Closeness Coefficient ($C = S^- / (S^+ + S^-)$)**")
                st.dataframe(topsis_res["result"], use_container_width=True)
