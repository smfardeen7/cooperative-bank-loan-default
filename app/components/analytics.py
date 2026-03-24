from __future__ import annotations
import pandas as pd, plotly.express as px, streamlit as st
def render_portfolio(df:pd.DataFrame,probs:pd.Series)->None:
 o=df.copy(); o["default_probability"]=probs; o["risk_category"]=pd.cut(o["default_probability"],bins=[-0.01,0.25,0.5,0.75,1.0],labels=["Low","Medium","High","Very High"]); st.plotly_chart(px.histogram(o,x="default_probability")); st.plotly_chart(px.pie(o,names="risk_category")); st.dataframe(o.sort_values("default_probability",ascending=False).head(50)); st.download_button("Download CSV",o.to_csv(index=False).encode(),"portfolio_predictions.csv")
