from __future__ import annotations
import plotly.graph_objects as go
def risk_gauge(probability:float)->go.Figure:
 s=probability*100; f=go.Figure(go.Indicator(mode="gauge+number",value=s,number={"suffix":"%"},gauge={"axis":{"range":[0,100]},"steps":[{"range":[0,25],"color":"green"},{"range":[25,50],"color":"yellow"},{"range":[50,75],"color":"orange"},{"range":[75,100],"color":"red"}]})); return f
