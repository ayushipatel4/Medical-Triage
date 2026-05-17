import streamlit as st
from pathlib import Path

photos_path = Path("data") / "photos"

st.set_page_config(page_title="ATTRA", layout="centered")

# --- Title ---
st.title("The At-Home Triage and Treatment Recommendation App (ATTRA)")

# --- Brief Explanation ---
st.write("""
ATTRA is designed to help individuals make informed decisions about their health 
from the comfort of home. Using evidence-based logic and structured clinical inputs, 
ATTRA provides three core tools:

- **Diagnosis Tool** – Helps identify likely conditions based on symptoms  
- **Triage Tool** – Assesses severity and recommends level of care  
""")

# --- Learn More Button ---
if st.button("Learn More"):
    st.switch_page("pages/learn_more.py")

st.markdown("---")


# ---------------------------
# SECTION: Diagnosis Tool
# ---------------------------

col1, col2 = st.columns([3, 1])

with col1:
    
    st.subheader("Diagnosis Tool")
    st.write("""
    The Diagnosis Tool analyzes your symptoms and medical history to estimate the most 
    likely conditions. It uses structured clinical features and pattern recognition to 
    provide a ranked list of possibilities.
    """)

    if st.button("Start Diagnosis"):
        st.switch_page("pages/diagnosis_main.py")

with col2:
    st.markdown("<div style='padding-top: 25px;'></div>", unsafe_allow_html=True)
    st.image(f"{photos_path}/doctor.png", width=300)     

st.markdown("---")


# ---------------------------
# SECTION: Triage Tool
# ---------------------------

col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Triage Tool")
    st.write("""
    The Triage Tool evaluates the urgency of your symptoms and provides guidance on 
    whether you will likely be admitted or discharged from an emergency department.
    This tool may assist but should NOT be solely relied on to determine whether you
    should seek emergency care. 
    """)

    if st.button("Start Triage"):
        st.switch_page("pages/triage_main.py")
        
with col2:
    st.markdown("<div style='padding-top: 25px;'></div>", unsafe_allow_html=True)
    st.image(f"{photos_path}/hospital_bed.png", width=300) 
    
st.markdown("---")
