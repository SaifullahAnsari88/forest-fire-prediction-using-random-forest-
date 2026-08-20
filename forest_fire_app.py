from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
st.set_page_config(page_title="Forest Fire Prediction",page_icon="🔥")
@st.cache_resource
def get_model():
    df=pd.read_csv(Path(__file__).with_name("forest_fire.csv")); df.columns=df.columns.str.strip(); df=df[df.Classes!="Classes"].dropna(); df.Classes=df.Classes.str.strip().map({"fire":1,"not fire":0})
    for col in df.columns:
        if col!="Classes": df[col]=pd.to_numeric(df[col],errors="coerce")
    df=df.dropna(); x,y=df.drop(columns="Classes"),df.Classes.astype(int); xt,xv,yt,yv=train_test_split(x,y,test_size=.2,random_state=42); model=RandomForestClassifier(n_estimators=100,random_state=42).fit(xt,yt); return model,x,accuracy_score(yv,model.predict(xv))
st.title("🔥 Forest Fire Prediction"); model,x,score=get_model(); st.metric("Validation accuracy",f"{score:.1%}")
with st.form("fire"):
    values={col:st.number_input(col,value=float(x[col].median())) for col in x.columns}; submit=st.form_submit_button("Predict fire risk")
if submit: st.success("🔥 FIRE" if model.predict(pd.DataFrame([values]))[0] else "✅ NOT FIRE")
