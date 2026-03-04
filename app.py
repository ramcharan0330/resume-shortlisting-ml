import streamlit as st
import pandas as pd
import re
import plotly.graph_objects as go
import plotly.express as px

from utils.file_handler import extract_text
from utils.text_processing import clean_text
from utils.similarity import calculate_similarity, classify_resume
from utils.skill_extraction import extract_skills

st.set_page_config(
    page_title="AI Resume Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "experience_level" not in st.session_state:
    st.session_state.experience_level = None

def apply_theme(dark):
    if dark:
        bg = "#0E1117"; sidebar_bg = "#161B22"; card_bg = "#1E2530"
        text = "#F0F6FC"; subtext = "#8B949E"; border = "#30363D"
        accent = "#58A6FF"; success_bg = "#1A3A2A"; success_txt = "#3FB950"
        warn_bg = "#3A2A1A"; warn_txt = "#D29922"; metric_bg = "#21262D"
    else:
        bg = "#F8FAFC"; sidebar_bg = "#FFFFFF"; card_bg = "#FFFFFF"
        text = "#0F172A"; subtext = "#64748B"; border = "#E2E8F0"
        accent = "#4A90E2"; success_bg = "#F0FDF4"; success_txt = "#16A34A"
        warn_bg = "#FFFBEB"; warn_txt = "#D97706"; metric_bg = "#F1F5F9"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {bg} !important;
        color: {text} !important;
        font-family: 'Inter', sans-serif !important;
    }}
    [data-testid="stSidebar"] {{
        background-color: {sidebar_bg} !important;
        border-right: 1px solid {border} !important;
    }}
    [data-testid="stSidebar"] * {{ color: {text} !important; }}
    .resume-card {{
        background: {card_bg};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }}
    .metric-box {{
        background: {metric_bg};
        border: 1px solid {border};
        border-radius: 12px;
        padding: 16px 12px;
        text-align: center;
    }}
    .metric-value {{ font-size: 28px; font-weight: 700; color: {accent}; }}
    .metric-label {{ font-size: 12px; color: {subtext}; text-transform: uppercase; letter-spacing: 0.8px; margin-top: 4px; }}
    .metric-sub {{ font-size: 11px; color: {subtext}; margin-top: 2px; }}
    .section-header {{
        font-size: 13px; font-weight: 600; text-transform: uppercase;
        letter-spacing: 1px; color: {subtext};
        margin: 20px 0 10px 0; padding-bottom: 6px;
        border-bottom: 1px solid {border};
    }}
    .skill-match {{
        display: inline-block; background: {success_bg}; color: {success_txt};
        border: 1px solid {success_txt}44; padding: 4px 12px;
        border-radius: 20px; font-size: 12px; font-weight: 500; margin: 3px;
    }}
    .skill-miss {{
        display: inline-block; background: {warn_bg}; color: {warn_txt};
        border: 1px solid {warn_txt}44; padding: 4px 12px;
        border-radius: 20px; font-size: 12px; font-weight: 500; margin: 3px;
    }}
    .strength-item {{
        background: {success_bg}; color: {success_txt};
        border-left: 3px solid {success_txt}; padding: 10px 14px;
        border-radius: 0 8px 8px 0; margin-bottom: 8px; font-size: 13px;
    }}
    .weakness-item {{
        background: {warn_bg}; color: {warn_txt};
        border-left: 3px solid {warn_txt}; padding: 10px 14px;
        border-radius: 0 8px 8px 0; margin-bottom: 8px; font-size: 13px;
    }}
    .level-card {{
        border: 2px solid {border}; border-radius: 12px; padding: 16px 20px;
        background: {card_bg}; margin-bottom: 10px;
    }}
    .stTextArea textarea {{
        background: {card_bg} !important; color: {text} !important;
        border: 1px solid {border} !important; border-radius: 10px !important;
    }}
    .stButton > button {{
        background: {accent} !important; color: white !important;
        border: none !important; border-radius: 8px !important;
        font-weight: 600 !important; padding: 10px 24px !important;
    }}
    #MainMenu, footer {{ visibility: hidden; }}
    .stDeployButton {{ display: none; }}
    </style>
    """, unsafe_allow_html=True)

apply_theme(st.session_state.dark_mode)

# ── HELPERS ──
def extract_experience(text):
    matches = re.findall(r'(\d+)\+?\s+years?', text.lower())
    return max([int(m) for m in matches], default=0)

def score_brevity(text):
    wc = len(text.split())
    if 400 <= wc <= 700: return 90
    elif 300 <= wc < 400: return 75
    elif 700 < wc <= 900: return 65
    else: return 45

def score_style(text):
    score = 50
    if re.search(r'\b(led|built|designed|developed|launched|improved|reduced|increased)\b', text.lower()):
        score += 20
    if re.search(r'\d+%|\$\d+|\d+x\b', text):
        score += 20
    if re.search(r'(summary|objective|experience|education|skills)', text.lower()):
        score += 10
    return min(score, 100)

def score_impact(text):
    score = 30
    if re.search(r'\d+%', text): score += 25
    if re.search(r'\$[\d,]+', text): score += 20
    if re.search(r'\d+[kKmMbB]\b|\d+,\d+', text): score += 15
    if re.search(r'\b(increased|decreased|reduced|improved|saved|generated)\b', text.lower()): score += 10
    return min(score, 100)

def score_badge(score):
    if score >= 70: color, label = "#16A34A", "EXCELLENT"
    elif score >= 45: color, label = "#D97706", "GOOD START"
    else: color, label = "#DC2626", "NEEDS WORK"
    return f"<span style='color:{color}; font-size:10px; font-weight:700; letter-spacing:1px;'>{label}</span>"

def display_gauge(score):
    color = "#E74C3C" if score < 40 else "#F1C40F" if score < 70 else "#2ECC71"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%", "font": {"size": 36, "color": color}},
        title={"text": "Overall Resume Match", "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"size": 11}},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [0, 40], "color": "#2D1515"},
                {"range": [40, 70], "color": "#2D2A15"},
                {"range": [70, 100], "color": "#152D1E"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.8, "value": score}
        }
    ))
    fig.update_layout(
        height=230, margin=dict(t=40, b=10, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#888"}
    )
    st.plotly_chart(fig, use_container_width=True)

def metric_card(label, value, sub=""):
    sub_html = f"<div class='metric-sub'>{sub}</div>" if sub else ""
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
        {sub_html}
    </div>""", unsafe_allow_html=True)

# ── SIDEBAR ──
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    dark = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    if dark != st.session_state.dark_mode:
        st.session_state.dark_mode = dark
        st.rerun()
    st.divider()
    mode = st.radio("**Mode**", ["👤 Candidate Mode", "🏢 Company Mode"], label_visibility="collapsed")
    mode = mode.split(" ", 1)[1]
    st.divider()
    required_experience = st.slider("📅 Required Experience (Years)", 0, 20, 2)
    selected_role = "All"
    if mode == "Company Mode":
        st.divider()
        selected_role = st.selectbox(
            "🎯 Filter by Role",
            ["All", "ML Engineer", "Data Analyst", "Backend Developer",
             "Frontend Developer", "DevOps Engineer", "Full Stack Developer",
             "Security Engineer", "iOS Developer"]
        )

# ── HEADER ──
st.markdown("""
<h1 style='margin:0; font-size:28px; font-weight:700;'>📄 Resume Shortlisting Using NLP and Classification Algorithms</h1>
<p style='color:#64748B; margin:4px 0 20px 0; font-size:14px;'>TF-IDF Similarity • Role Classification • Skill Gap Analysis </p>
""", unsafe_allow_html=True)

# ── EXPERIENCE LEVEL SELECTOR ──
if st.session_state.experience_level is None and mode == "Candidate Mode":
    st.markdown("## What best describes you?")
    st.markdown("<p style='color:#64748B;'>Our AI will use this to personalize your resume review.</p>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("<div class='level-card'><b>🎓 Entry-level</b><br><span style='font-size:12px;color:#64748B;'>Students & recent graduates. Less than 2 years.</span></div>", unsafe_allow_html=True)
        if st.button("Choose Entry-level", use_container_width=True):
            st.session_state.experience_level = "Entry-level"
            st.rerun()
    with c2:
        st.markdown("<div class='level-card'><b>💼 Mid-level</b><br><span style='font-size:12px;color:#64748B;'>2 to 10 years of relevant experience.</span></div>", unsafe_allow_html=True)
        if st.button("Choose Mid-level", use_container_width=True):
            st.session_state.experience_level = "Mid-level"
            st.rerun()
    with c3:
        st.markdown("<div class='level-card'><b>🏆 Senior-level</b><br><span style='font-size:12px;color:#64748B;'>More than 10 years of relevant experience.</span></div>", unsafe_allow_html=True)
        if st.button("Choose Senior-level", use_container_width=True):
            st.session_state.experience_level = "Senior-level"
            st.rerun()
    st.stop()

# ════════════════════════════════════════
# CANDIDATE MODE
# ════════════════════════════════════════
if mode == "Candidate Mode":
    level = st.session_state.experience_level
    col_lv, col_reset = st.columns([6, 1])
    with col_lv:
        st.markdown(f"**Experience Level:** `{level}`")
    with col_reset:
        if st.button("↩ Change"):
            st.session_state.experience_level = None
            st.rerun()

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown("<div class='section-header'>📋 Job Description</div>", unsafe_allow_html=True)
        job_description = st.text_area("jd", height=200, label_visibility="collapsed",
                                       placeholder="Paste the full job description here…")
    with col_right:
        st.markdown("<div class='section-header'>📎 Your Resume</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("resume", type=["txt", "pdf", "docx"], label_visibility="collapsed")

    analyze_btn = st.button("🔍 Analyze My Resume", use_container_width=True)

    if analyze_btn:
        if not uploaded_file or not job_description.strip():
            st.error("⚠️ Please upload your resume AND paste a job description.")
        else:
            with st.spinner("Analyzing your resume…"):
                resume_text = extract_text(uploaded_file)
                cleaned_res = clean_text(resume_text)
                cleaned_job = clean_text(job_description)
                similarity = calculate_similarity(cleaned_res, cleaned_job)
                classification = classify_resume(cleaned_res)
                matched_skills, missing_skills = extract_skills(cleaned_res, cleaned_job)
                experience = extract_experience(resume_text)
                exp_match = experience >= required_experience
                impact_score = score_impact(resume_text)
                brevity_score = score_brevity(resume_text)
                style_score = score_style(resume_text)
                skill_score = min(len(matched_skills) * 12, 100)
                overall = round((similarity * 0.35 + skill_score * 0.35 + impact_score * 0.15 + style_score * 0.15), 1)

            # ── TOP SCORE CARD ──
            overall_color = "#2ECC71" if overall >= 70 else "#F1C40F" if overall >= 45 else "#E74C3C"
            score_items = [
                (impact_score, "IMPACT", score_badge(impact_score)),
                (brevity_score, "BREVITY", score_badge(brevity_score)),
                (style_score, "STYLE", score_badge(style_score)),
                (skill_score, "SKILLS", score_badge(skill_score)),
            ]
            score_html = ""
            for s, l, badge in score_items:
                score_html += (
                    "<div style='text-align:center;'>"
                    "<div style='font-size:20px;font-weight:700;'>" + str(s) +
                    "<span style='font-size:11px;color:#64748B;'>/100</span></div>"
                    "<div style='font-size:11px;color:#64748B;'>" + l + "</div>"
                    + badge +
                    "</div>"
                )

            st.markdown(
                "<div class='resume-card'>"
                "<div style='display:flex;align-items:center;gap:24px;flex-wrap:wrap;'>"
                "<div style='text-align:center;'>"
                "<div style='width:72px;height:72px;border-radius:50%;border:4px solid " + overall_color + ";"
                "display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:700;'>"
                + str(int(overall)) +
                "</div>"
                "<div style='font-size:10px;color:#64748B;margin-top:4px;'>OVERALL</div>"
                "</div>"
                "<div style='flex:1;min-width:220px;'>"
                "<div style='display:flex;justify-content:space-between;margin-bottom:8px;'>"
                + score_html +
                "</div></div></div></div>",
                unsafe_allow_html=True
            )

            # ── GAUGE + METRICS ──
            left_col, right_col = st.columns([1.1, 1], gap="large")
            with left_col:
                st.markdown("<div class='resume-card'>", unsafe_allow_html=True)
                display_gauge(similarity)
                m1, m2, m3 = st.columns(3)
                with m1: metric_card("Match", str(similarity) + "%")
                with m2: metric_card("Experience", str(experience) + " yrs", "detected")
                with m3: metric_card("Skills", str(len(matched_skills)), "matched")
                st.markdown("</div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='resume-card'>"
                    "<b>🎯 Predicted Role:</b> <code>" + classification + "</code>"
                    "&nbsp;&nbsp;<b>Level:</b> <code>" + level + "</code>"
                    "</div>",
                    unsafe_allow_html=True
                )

            with right_col:
                st.markdown("<div class='resume-card'>", unsafe_allow_html=True)
                st.markdown("<div class='section-header'>🟢 Strengths</div>", unsafe_allow_html=True)
                strengths = []
                if skill_score >= 50: strengths.append("Strong skill alignment with the job")
                if exp_match: strengths.append("Meets the experience requirement")
                if impact_score >= 60: strengths.append("Good use of quantifiable achievements")
                if brevity_score >= 70: strengths.append("Well-sized resume (good brevity)")
                if style_score >= 70: strengths.append("Strong action verbs and writing style")
                if not strengths: strengths.append("Resume uploaded — see improvements below")
                for s in strengths:
                    st.markdown("<div class='strength-item'>✓ " + s + "</div>", unsafe_allow_html=True)

                st.markdown("<div class='section-header' style='margin-top:16px;'>🔴 Areas to Improve</div>", unsafe_allow_html=True)
                weaknesses = []
                if skill_score < 50: weaknesses.append("Low skill match — add more relevant skills")
                if not exp_match: weaknesses.append("Experience may be below the required level")
                if impact_score < 60: weaknesses.append("Add metrics: %, $, numbers to show impact")
                if brevity_score < 60: weaknesses.append("Resume length needs adjustment")
                if style_score < 60: weaknesses.append("Use stronger action verbs (led, built, designed…)")
                if not weaknesses: weaknesses.append("Great resume! Minor polish may still help.")
                for w in weaknesses:
                    st.markdown("<div class='weakness-item'>⚠ " + w + "</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # ── SKILLS ──
            st.markdown("<div class='resume-card'>", unsafe_allow_html=True)
            sk1, sk2 = st.columns(2)
            with sk1:
                st.markdown("<div class='section-header'>✅ Matched Skills</div>", unsafe_allow_html=True)
                if matched_skills:
                    st.markdown(" ".join("<span class='skill-match'>" + s + "</span>" for s in matched_skills), unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:#64748B;font-size:13px;'>No strong skill matches found.</span>", unsafe_allow_html=True)
            with sk2:
                st.markdown("<div class='section-header'>❌ Missing Skills</div>", unsafe_allow_html=True)
                if missing_skills:
                    st.markdown(" ".join("<span class='skill-miss'>" + s + "</span>" for s in missing_skills), unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:#64748B;font-size:13px;'>No obvious skill gaps detected.</span>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # ── BAR CHART ──
            st.markdown("<div class='resume-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>📊 Score Breakdown</div>", unsafe_allow_html=True)
            fig_bar = px.bar(
                x=["Impact", "Brevity", "Style", "Skills", "Overall Match"],
                y=[impact_score, brevity_score, style_score, skill_score, similarity],
                color=[impact_score, brevity_score, style_score, skill_score, similarity],
                color_continuous_scale=["#E74C3C", "#F1C40F", "#2ECC71"],
                range_color=[0, 100],
                text_auto=True,
                labels={"x": "", "y": "Score /100"}
            )
            fig_bar.update_layout(
                height=260, margin=dict(t=10, b=10, l=0, r=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False, showlegend=False,
                yaxis=dict(range=[0, 110], gridcolor="#30363D")
            )
            fig_bar.update_traces(marker_line_width=0)
            st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ════════════════════════════════════════
# COMPANY MODE
# ════════════════════════════════════════
elif mode == "Company Mode":
    st.markdown("<div class='section-header'>📋 Job Description</div>", unsafe_allow_html=True)
    job_description = st.text_area("jd2", height=150, label_visibility="collapsed",
                                   placeholder="Paste job description here…")
    st.markdown("<div class='section-header'>📎 Upload Candidate Resumes</div>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader("resumes", type=["txt", "pdf", "docx"],
                                      accept_multiple_files=True, label_visibility="collapsed")

    if st.button("🔍 Rank All Candidates", use_container_width=True):
        if not uploaded_files or not job_description.strip():
            st.error("⚠️ Upload resumes and enter a job description.")
        else:
            results = []
            progress = st.progress(0, text="Analyzing candidates…")
            for i, file in enumerate(uploaded_files):
                resume_text = extract_text(file)
                cleaned_res = clean_text(resume_text)
                cleaned_job = clean_text(job_description)
                sim = calculate_similarity(cleaned_res, cleaned_job)
                role = classify_resume(cleaned_res)
                exp = extract_experience(resume_text)
                matched, missing = extract_skills(cleaned_res, cleaned_job)
                impact = score_impact(resume_text)
                brevity = score_brevity(resume_text)
                style = score_style(resume_text)
                skills_s = min(len(matched) * 12, 100)
                ov = round(sim * 0.35 + skills_s * 0.35 + impact * 0.15 + style * 0.15, 1)
                results.append({
                    "Candidate": file.name.replace(".pdf", "").replace(".docx", "").replace(".txt", ""),
                    "Overall Score": ov,
                    "Match %": sim,
                    "Skills Score": skills_s,
                    "Impact Score": impact,
                    "Experience (yrs)": exp,
                    "Exp. Match": "✅" if exp >= required_experience else "❌",
                    "Predicted Role": role,
                    "Matched Skills": len(matched),
                    "Missing Skills": len(missing),
                })
                progress.progress((i + 1) / len(uploaded_files), text=f"Analyzed {i+1}/{len(uploaded_files)}")
            progress.empty()
            df = pd.DataFrame(results)
            if selected_role != "All":
                df = df[df["Predicted Role"] == selected_role]
            df = df[df["Experience (yrs)"] >= required_experience]
            df = df.sort_values("Overall Score", ascending=False).reset_index(drop=True)
            df.index += 1
            if df.empty:
                st.warning("No candidates match the selected filters.")
            else:
                best = df.iloc[0]
                st.markdown(
                    "<div class='resume-card' style='border-left:4px solid #2ECC71;'>"
                    "🏆 <b>Best Candidate: " + str(best['Candidate']) + "</b> — "
                    "Score: <b>" + str(best['Overall Score']) + "%</b> | "
                    "Match: <b>" + str(best['Match %']) + "%</b> | "
                    "Role: <b>" + str(best['Predicted Role']) + "</b>"
                    "</div>",
                    unsafe_allow_html=True
                )
                st.markdown("<div class='section-header'>📊 Candidate Rankings</div>", unsafe_allow_html=True)
                st.dataframe(df, use_container_width=True, height=400)
                fig2 = px.bar(df, x="Candidate", y="Overall Score",
                              color="Overall Score",
                              color_continuous_scale=["#E74C3C", "#F1C40F", "#2ECC71"],
                              range_color=[0, 100], text_auto=True,
                              title="Candidate Score Comparison")
                fig2.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
                st.plotly_chart(fig2, use_container_width=True)