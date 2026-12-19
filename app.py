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
        if k.startswith(("alt_input_", "crit_input_", "w_box_", "t_box_", "editor_", "num_alts_", "num_crits_")):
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

    default_w = round(1.0 / num_crits, 2)
    weights = {c: default_w for c in crit_names}
    types = {c: "benefit" for c in crit_names}

    st.session_state.company_name = ""
    st.session_state.problem_desc = ""
    st.session_state.alt_names_list = alt_names
    st.session_state.crit_names_list = crit_names
    st.session_state.df = df
    st.session_state.weights = weights
    st.session_state.types = types
    if "show_results" in st.session_state:
        del st.session_state["show_results"]


def load_novapay_demo():
    clear_input_state()
    df, weights, types = get_demo_data()
    st.session_state.company_name = "NovaPay (FinTech)"
    st.session_state.problem_desc = (
        "Selecting the optimal Cloud Infrastructure Provider to host servers and"
        " databases with the best balance of monthly cost, migration speed,"
        " system performance, and security compliance."
    )
    st.session_state.alt_names_list = list(df.index)
    st.session_state.crit_names_list = list(df.columns)
    st.session_state.df = df
    st.session_state.weights = weights
    st.session_state.types = types
    if "show_results" in st.session_state:
        del st.session_state["show_results"]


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


if "initialized" not in st.session_state:
    reset_to_blank(3, 3)
    st.session_state.initialized = True

v = st.session_state.get("widget_v", 0)

# ==========================================
# 3. Sidebar (Control Panel)
# ==========================================
with st.sidebar:
    st.markdown("## 🎯 DecidePro DSS")
    st.caption("Dynamic Multi-Criteria Decision System")
    st.divider()

    st.markdown("### ⚡ Quick Actions")
    if st.button("🧹 Clear / Start New Problem", use_container_width=True):
        reset_to_blank(3, 3)
        st.rerun()

    if st.button(
        "☁️ Load NovaPay Team Case", use_container_width=True, type="primary"
    ):
        load_novapay_demo()
        st.rerun()

    if st.button("🎲 Generate Random Problem", use_container_width=True):
        load_random_scenario()
        st.rerun()

    st.divider()
    st.info(
        "💡 **How to Use:**\n"
        "1. Enter the company name and business problem (or click **Generate Random Problem**).\n"
        "2. Set the number and names of alternatives & criteria.\n"
        "3. Input weights, goals, and performance values.\n"
        "4. Click **Calculate** to view rankings & insights."
    )

# ==========================================
# 4. Hero Banner
# ==========================================
st.markdown(
    """
<div class="hero-banner">
    <h1>🎯 DecidePro — Intelligent Decision Support System</h1>
    <p>Build your decision model from scratch: Define your problem, enter alternatives & criteria, and get instant recommendations.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 5. Section A: Problem Definition & Model Setup
# ==========================================
st.markdown("### 📌 A. Problem Definition & Model Setup")
with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    with c1:
        st.session_state.company_name = st.text_input(
            "🏢 Company / Organization Name",
            value=st.session_state.company_name,
            placeholder="e.g., NovaPay, Cairo Bank, Nile Factory...",
        )
    with c2:
        st.session_state.problem_desc = st.text_area(
            "📝 Business Problem to Solve",
            value=st.session_state.problem_desc,
            placeholder=(
                "Describe the decision problem (e.g., Choosing the best cloud"
                " provider or supplier)..."
            ),
            height=70,
        )

    st.divider()

    col_setup1, col_setup2 = st.columns(2)

    with col_setup1:
        st.markdown("**1️⃣ Alternatives Setup**")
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
        st.markdown("**2️⃣ Criteria Setup**")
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
            new_crit_names.append(
                cname if cname.strip() else f"Criterion {j+1}"
            )

    if (
        new_alt_names != st.session_state.alt_names_list
        or new_crit_names != st.session_state.crit_names_list
    ):
        old_df = st.session_state.df
        updated_data = {}
        updated_w = {}
        updated_t = {}

        for j, cname in enumerate(new_crit_names):
            old_cname = (
                st.session_state.crit_names_list[j]
                if j < len(st.session_state.crit_names_list)
                else None
            )
            updated_w[cname] = (
                st.session_state.weights.get(old_cname, 0.25)
                if old_cname
                else 0.25
            )
            updated_t[cname] = (
                st.session_state.types.get(old_cname, "benefit")
                if old_cname
                else "benefit"
            )

            col_vals = []
            for i, aname in enumerate(new_alt_names):
                old_aname = (
                    st.session_state.alt_names_list[i]
                    if i < len(st.session_state.alt_names_list)
                    else None
                )
                if (
                    old_aname
                    and old_cname
                    and old_aname in old_df.index
                    and old_cname in old_df.columns
                ):
                    col_vals.append(float(old_df.loc[old_aname, old_cname]))
                else:
                    col_vals.append(0.0)
            updated_data[cname] = col_vals

        new_df = pd.DataFrame(updated_data, index=new_alt_names)
        new_df.index.name = "Alternative"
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
st.markdown("### 📊 B. Data Input & Criteria Weights")
with st.container(border=True):
    st.markdown("**1️⃣ Criteria Weights & Type (Benefit ↑ vs. Cost ↓):**")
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
                format_func=lambda x: "Benefit (↑ Higher is better)"
                if x == "benefit"
                else "Cost (↓ Lower is better)",
                index=0
                if st.session_state.types.get(col_name, "benefit") == "benefit"
                else 1,
                key=f"t_box_{v}_{idx}_{col_name}",
            )
            current_weights[col_name] = w
            current_types[col_name] = t

    total_w = sum(current_weights.values())
    if round(total_w, 2) == 1.0:
        st.success(f"✅ Weights are balanced (Total = {total_w:.2f})")
    else:
        st.warning(
            f"⚠️ Total Weight = {total_w:.2f} (The system will auto-normalize"
            " weights to 1.00 during calculation)."
        )

    st.divider()
    st.markdown(
        "**2️⃣ Enter Values for Each Alternative (Cost, Quality, Time, Risk,"
        " etc.):**"
    )
    edited_df = st.data_editor(
        st.session_state.df,
        key=f"editor_{st.session_state.get('editor_v', 0)}",
        use_container_width=True,
    )

# ==========================================
# 7. Section C: Apply Decision Techniques
# ==========================================
st.markdown("### ⚙️ C. Apply Decision Techniques")
with st.container(border=True):
    col_m1, col_m2 = st.columns([3, 1])
    with col_m1:
        selected_methods = st.multiselect(
            "Select Two Techniques to Apply & Compare:",
            options=["Weighted Decision Matrix", "TOPSIS"],
            default=["Weighted Decision Matrix", "TOPSIS"],
        )
    with col_m2:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button(
            "🚀 Calculate", type="primary", use_container_width=True
        )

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
        st.error("⚠️ Please select at least one decision technique.")
    else:
        st.session_state.show_results = True
        st.session_state.df = edited_df
        st.session_state.weights = current_weights
        st.session_state.types = current_types

        comp_title = (
            st.session_state.company_name
            if st.session_state.company_name.strip()
            else "Your Organization"
        )
        st.markdown(f"### 🏆 D. Results & Recommendation for {comp_title}")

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

        # Winner Cards
        card_cols = st.columns(len(selected_methods))
        idx = 0
        if dm_res:
            best_dm = dm_res["best"]
            score_dm = dm_res["result"].loc[best_dm, "Score"]
            with card_cols[idx]:
                st.markdown(
                    f"""
                <div class="winner-card">
                    <span class="winner-badge">Weighted Decision Matrix — #1 Best Choice</span>
                    <div class="winner-title">🥇 {best_dm}</div>
                    <div class="winner-sub">Total Weighted Score: <b>{score_dm:.4f}</b> ({score_dm*100:.1f}%)</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            idx += 1

        if topsis_res:
            best_tp = topsis_res["best"]
            score_tp = topsis_res["result"].loc[best_tp, "C (Closeness)"]
            with card_cols[idx]:
                st.markdown(
                    f"""
                <div class="winner-card" style="background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%); box-shadow: 0 8px 20px -4px rgba(37, 99, 235, 0.35);">
                    <span class="winner-badge">TOPSIS Method — #1 Best Choice</span>
                    <div class="winner-title">🥇 {best_tp}</div>
                    <div class="winner-sub">Closeness Coefficient (C): <b>{score_tp:.4f}</b> ({score_tp*100:.1f}%)</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        tab1, tab2, tab3 = st.tabs([
            "📊 Rankings & Charts",
            "⚖️ Comparison & Explanation",
            "🧮 Step-by-Step Math",
        ])

        with tab1:
            r_cols = st.columns(len(selected_methods))
            c_i = 0
            if dm_res:
                with r_cols[c_i]:
                    st.markdown("#### Weighted Decision Matrix Ranking")
                    st.dataframe(dm_res["result"], use_container_width=True)
                    fig1 = px.bar(
                        dm_res["result"].reset_index(),
                        x="Alternative",
                        y="Score",
                        color="Alternative",
                        text="Score",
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
                    st.markdown("#### TOPSIS Ranking")
                    st.dataframe(topsis_res["result"], use_container_width=True)
                    fig2 = px.bar(
                        topsis_res["result"].reset_index(),
                        x="Alternative",
                        y="C (Closeness)",
                        color="Alternative",
                        text="C (Closeness)",
                        title="TOPSIS Closeness Coefficient (C)",
                    )
                    fig2.update_traces(textposition="outside")
                    fig2.update_layout(
                        showlegend=False, yaxis=dict(range=[0, 1.1])
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            if dm_res:
                st.markdown(
                    "#### 🕸️ Multi-Criteria Profile (Normalized Radar Chart)"
                )
                norm_data = dm_res["normalized"].reset_index()
                fig_radar = go.Figure()
                categories = list(edited_df.columns)
                for _, row in norm_data.iterrows():
                    fig_radar.add_trace(
                        go.Scatterpolar(
                            r=[row[c] for c in categories],
                            theta=categories,
                            fill="toself",
                            name=row["Alternative"],
                        )
                    )
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                )
                st.plotly_chart(fig_radar, use_container_width=True)

        with tab2:
            if dm_res and topsis_res:
                comp_df = pd.DataFrame({
                    "DM Score": dm_res["result"]["Score"],
                    "DM Rank": dm_res["result"]["Rank"],
                    "TOPSIS Closeness (C)": topsis_res["result"][
                        "C (Closeness)"
                    ],
                    "TOPSIS Rank": topsis_res["result"]["Rank"],
                })
                st.dataframe(comp_df, use_container_width=True)

                if dm_res["best"] != topsis_res["best"]:
                    st.info(
                        "### 💡 Why Did the Two Techniques Produce Different"
                        " Top Choices?\n\n"
                        f"* **Weighted Decision Matrix** selected"
                        f" **{dm_res['best']}** because linear additive"
                        " scoring heavily rewards strong performance in"
                        " low-cost/fast-time criteria, compensating for weaker"
                        " scores in other areas.\n"
                        f"* **TOPSIS** selected **{topsis_res['best']}**"
                        " because it measures the geometric Euclidean distance"
                        " from both the Ideal Best (Dream A+) and Ideal Worst"
                        " (Nightmare A-) solutions, penalizing alternatives"
                        " that underperform in high-weight critical"
                        " criteria.\n\n"
                        f"### 🎯 Final Recommendation for {comp_title}:\n"
                        f"We recommend adopting the **TOPSIS decision"
                        f" ({topsis_res['best']})** as it provides the most"
                        " balanced trade-off and minimizes operational risk"
                        " across critical criteria."
                    )
                else:
                    st.success(
                        "### 🎯 Full Consensus Across Both Techniques!\n"
                        f"Both Weighted Decision Matrix and TOPSIS agree that"
                        f" **{dm_res['best']}** is the optimal choice for"
                        f" {comp_title}."
                    )
            else:
                st.warning(
                    "Select both techniques above to view the side-by-side"
                    " comparison and joint recommendation."
                )

        with tab3:
            if dm_res:
                st.markdown("#### 1️⃣ Decision Matrix Intermediate Tables")
                c_a, c_b = st.columns(2)
                with c_a:
                    st.caption("Normalized Matrix (0 to 1)")
                    st.dataframe(dm_res["normalized"], use_container_width=True)
                with c_b:
                    st.caption("Weighted Normalized Matrix")
                    st.dataframe(dm_res["weighted"], use_container_width=True)
            if topsis_res:
                st.markdown("#### 2️⃣ TOPSIS Intermediate Tables & Ideal Solutions")
                c_c, c_d = st.columns(2)
                with c_c:
                    st.caption("Vector Normalized Matrix")
                    st.dataframe(
                        topsis_res["normalized"], use_container_width=True
                    )
                with c_d:
                    st.caption("Weighted Normalized Matrix")
                    st.dataframe(topsis_res["weighted"], use_container_width=True)
                c_e, c_f = st.columns(2)
                with c_e:
                    st.success("**Ideal Best (Dream A+):**")
                    st.write(topsis_res["ideal_best"])
                with c_f:
                    st.error("**Ideal Worst (Nightmare A-):**")
                    st.write(topsis_res["ideal_worst"])
