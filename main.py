import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go

# ── CONFIG ──────────────────────────────────────────────────
st.set_page_config(
    page_title="MotorPrime · Saúde de Máquinas",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── ESTILOS ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Grotesk:wght@500;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #0b0f1a; color: #e2e8f0; }
section[data-testid="stSidebar"] { background: #0f1729; border-right: 1px solid #1e2d4a; }
.kpi-card { background: linear-gradient(135deg, #111827 0%, #1a2235 100%); border: 1px solid #1e3a5f; border-radius: 14px; padding: 22px 24px; text-align: center; position: relative; overflow: hidden; }
.kpi-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px; background: linear-gradient(90deg, #f5c518, #e8a800); border-radius: 14px 14px 0 0; }
.kpi-label { font-size: 11px; font-weight: 600; letter-spacing: 1.4px; text-transform: uppercase; color: #64748b; margin-bottom: 8px; }
.kpi-value { font-family: 'Space Grotesk', sans-serif; font-size: 36px; font-weight: 700; color: #f5c518; line-height: 1; }
.kpi-sub { font-size: 12px; color: #475569; margin-top: 6px; }
.kpi-card-red::before { background: linear-gradient(90deg, #ef4444, #dc2626); }
.kpi-card-red .kpi-value { color: #f87171; }
.kpi-card-green::before { background: linear-gradient(90deg, #22c55e, #16a34a); }
.kpi-card-green .kpi-value { color: #4ade80; }
.kpi-card-blue::before { background: linear-gradient(90deg, #3b82f6, #1d4ed8); }
.kpi-card-blue .kpi-value { color: #60a5fa; }
.kpi-card-orange::before { background: linear-gradient(90deg, #f97316, #ea580c); }
.kpi-card-orange .kpi-value { color: #fb923c; }
.insight-box { background: linear-gradient(135deg, #0f2444 0%, #0a1628 100%); border: 1px solid #1e3a5f; border-left: 4px solid #f5c518; border-radius: 10px; padding: 20px 24px; margin-top: 8px; }
.insight-title { font-family: 'Space Grotesk', sans-serif; font-size: 13px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; color: #f5c518; margin-bottom: 10px; }
.insight-text { font-size: 14px; color: #cbd5e1; line-height: 1.7; }
.section-header { font-family: 'Space Grotesk', sans-serif; font-size: 18px; font-weight: 700; color: #f1f5f9; margin-bottom: 4px; }
.section-sub { font-size: 12px; color: #475569; margin-bottom: 16px; letter-spacing: 0.5px; }
.limites-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.limites-table th { background: #1e2d4a; color: #94a3b8; padding: 10px 14px; text-align: left; font-size: 11px; letter-spacing: 1px; text-transform: uppercase; }
.limites-table td { padding: 10px 14px; border-bottom: 1px solid #1e2d4a; color: #e2e8f0; }
.limites-table tr:hover td { background: #111827; }
.normal  { color: #4ade80; font-weight: 600; }
.atencao { color: #fb923c; font-weight: 600; }
.critico { color: #f87171; font-weight: 600; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
div[data-testid="stMetric"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── PALETA ──────────────────────────────────────────────────
PLOT_BG  = "#0b0f1a"
PAPER_BG = "#0b0f1a"
GRID_CLR = "#1e2d4a"
TEXT_CLR = "#94a3b8"
GOLD     = "#f5c518"
RED      = "#f87171"
GREEN    = "#4ade80"
BLUE     = "#60a5fa"
ORANGE   = "#fb923c"

def apply_dark_theme(fig, height=400):
    fig.update_layout(
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        font_color=TEXT_CLR, height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="#111827", bordercolor="#1e2d4a", borderwidth=1, font_color="#cbd5e1"),
    )
    fig.update_xaxes(gridcolor=GRID_CLR, zerolinecolor=GRID_CLR, color=TEXT_CLR)
    fig.update_yaxes(gridcolor=GRID_CLR, zerolinecolor=GRID_CLR, color=TEXT_CLR)
    return fig

# ── LIMITES OPERACIONAIS (calculados das máquinas saudáveis) ─
LIMITES = {
    "Temperatura do Ar (K)":          {"min": 295.3,  "max": 304.5,  "unidade": "K"},
    "Temperatura do Processo (K)":    {"min": 305.7,  "max": 313.8,  "unidade": "K"},
    "Rotação (RPM)":                  {"min": 1168.0, "max": 2695.0, "unidade": "RPM"},
    "Torque (Nm)":                    {"min": 12.6,   "max": 70.0,   "unidade": "Nm"},
    "Desgaste da Ferramenta (min)":   {"min": 0.0,    "max": 246.0,  "unidade": "min"},
}

# ── CARREGA E PROCESSA ───────────────────────────────────────
@st.cache_data
def carregar_dados():
    df = pd.read_csv("ai4i2020.csv")
    df.columns = df.columns.str.strip()

    rename = {
        "Air temperature [K]":       "Temperatura do Ar (K)",
        "Process temperature [K]":   "Temperatura do Processo (K)",
        "Rotational speed [rpm]":    "Rotação (RPM)",
        "Torque [Nm]":               "Torque (Nm)",
        "Tool wear [min]":           "Desgaste da Ferramenta (min)",
    }
    df = df.rename(columns=rename)
    cols_num = list(rename.values())
    df = df.dropna(subset=cols_num)

    # ── Verificação de faixa operacional (valores ORIGINAIS) ──
    def verificar(row):
        fora = []
        for col, lim in LIMITES.items():
            if row[col] < lim["min"] or row[col] > lim["max"]:
                fora.append(col)
        return fora

    df["sensores_fora"]   = df[cols_num].apply(verificar, axis=1)
    df["qtd_fora"]        = df["sensores_fora"].apply(len)
    df["operacao_normal"] = df["qtd_fora"].apply(
        lambda x: "✅ Normal" if x == 0 else "⚠️ Atenção" if x == 1 else "🚨 Crítico"
    )

    # ── PCA (sobre valores normalizados) ──────────────────────
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(df[cols_num])
    pca     = PCA(n_components=3)
    X_pca   = pca.fit_transform(X_scaled)

    df["PC1"] = X_pca[:, 0]
    df["PC2"] = X_pca[:, 1]
    df["PC3"] = X_pca[:, 2]
    df["Status"] = df["Machine failure"].map({0: "Saudável", 1: "Falha"})

    centro  = np.array([df["PC1"].mean(), df["PC2"].mean()])
    dist    = np.sqrt((df["PC1"] - centro[0])**2 + (df["PC2"] - centro[1])**2)
    df["Saude"] = ((1 - dist / dist.max()) * 100).round(1)

    variancia = pca.explained_variance_ratio_
    return df, cols_num, variancia, pca

df, cols_num, variancia, pca = carregar_dados()

# ── SIDEBAR ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:16px 0 24px'>
        <div style='font-family:Space Grotesk; font-size:22px; font-weight:700; color:#f5c518'>⚙️ MOTORPRIME</div>
        <div style='font-size:11px; color:#475569; letter-spacing:1.5px; margin-top:4px'>PAINEL DE SAÚDE DE MÁQUINAS</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔧 Filtros")
    tipo_sel = st.multiselect("Tipo de Máquina", options=df["Type"].unique().tolist(),
                               default=df["Type"].unique().tolist(), help="L=Low · M=Medium · H=High")
    status_sel = st.multiselect("Status de Falha", options=["Saudável", "Falha"], default=["Saudável", "Falha"])
    op_sel = st.multiselect("Operação Normal", options=["✅ Normal", "⚠️ Atenção", "🚨 Crítico"],
                             default=["✅ Normal", "⚠️ Atenção", "🚨 Crítico"])
    saude_min = st.slider("Score de Saúde mínimo (%)", 0, 100, 0)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:11px; color:#334155; line-height:1.9'>
        <b style='color:#475569'>DATASET</b><br>AI4I 2020 · UCI Repository<br>10.000 registros · 5 sensores<br><br>
        <b style='color:#475569'>MÉTODO</b><br>PCA · sklearn · n_components=3<br>StandardScaler · SQLite<br><br>
        <b style='color:#475569'>CRITÉRIO DE SAÚDE</b><br>Faixa operacional dos 5 sensores<br>+ Score PCA (distância do centro)
    </div>
    """, unsafe_allow_html=True)

# ── FILTRO ───────────────────────────────────────────────────
df_f = df[
    df["Type"].isin(tipo_sel) &
    df["Status"].isin(status_sel) &
    df["operacao_normal"].isin(op_sel) &
    (df["Saude"] >= saude_min)
].copy()

# ── HEADER ───────────────────────────────────────────────────
st.markdown("""
<h1 style='font-size:28px; color:#f1f5f9; margin-bottom:2px'>Análise de Saúde de Máquinas Industriais</h1>
<p style='color:#475569; font-size:13px; margin-top:0'>PCA — Componentes Principais · Engenharia Inteligente de Dados · Grupo 6</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ── KPIs ─────────────────────────────────────────────────────
total      = len(df_f)
n_falhas   = int(df_f["Machine failure"].sum())
pct_falha  = (n_falhas / total * 100) if total > 0 else 0
saude_med  = df_f["Saude"].mean()
var_acum   = variancia.cumsum()[-1] * 100
n_critico  = (df_f["operacao_normal"] == "🚨 Crítico").sum()
n_atencao  = (df_f["operacao_normal"] == "⚠️ Atenção").sum()
n_normal   = (df_f["operacao_normal"] == "✅ Normal").sum()

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f'<div class="kpi-card kpi-card-blue"><div class="kpi-label">Registros Analisados</div><div class="kpi-value">{total:,}</div><div class="kpi-sub">leituras de sensores</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="kpi-card {"kpi-card-red" if n_falhas > 0 else "kpi-card-green"}"><div class="kpi-label">Falhas Detectadas</div><div class="kpi-value">{n_falhas}</div><div class="kpi-sub">{pct_falha:.1f}% do total</div></div>', unsafe_allow_html=True)
with k3:
    cor3 = "kpi-card-green" if saude_med >= 80 else "kpi-card-red" if saude_med < 60 else "kpi-card-yellow"
    st.markdown(f'<div class="kpi-card {cor3}"><div class="kpi-label">Score de Saúde Médio</div><div class="kpi-value">{saude_med:.1f}%</div><div class="kpi-sub">baseado no PCA</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="kpi-card kpi-card-yellow"><div class="kpi-label">Variância Preservada</div><div class="kpi-value">{var_acum:.1f}%</div><div class="kpi-sub">em 3 componentes (meta ≥85%)</div></div>', unsafe_allow_html=True)
with k5:
    st.markdown(f'<div class="kpi-card kpi-card-orange"><div class="kpi-label">Fora da Faixa Normal</div><div class="kpi-value">{n_critico + n_atencao:,}</div><div class="kpi-sub">{n_critico} críticos · {n_atencao} atenção</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── SEÇÃO: FAIXA OPERACIONAL ──────────────────────────────────
st.markdown('<div class="section-header">🌡️ Faixas de Operação Normal dos Sensores</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Limites calculados a partir das 9.661 leituras de máquinas saudáveis no dataset. Fora dessas faixas = anomalia operacional.</div>', unsafe_allow_html=True)

col_tab, col_op = st.columns([2, 3])

with col_tab:
    linhas_html = ""
    for sensor, lim in LIMITES.items():
        nome_curto = sensor.replace(" (K)", "").replace(" (RPM)", "").replace(" (Nm)", "").replace(" (min)", "")
        linhas_html += f"<tr><td>{nome_curto}</td><td style='color:#60a5fa'>{lim['min']}</td><td style='color:#f87171'>{lim['max']}</td><td style='color:#94a3b8'>{lim['unidade']}</td></tr>"
    st.markdown(f"""
    <table class="limites-table">
        <thead><tr><th>Sensor</th><th>Mínimo</th><th>Máximo</th><th>Unidade</th></tr></thead>
        <tbody>{linhas_html}</tbody>
    </table>
    <br>
    <div style='font-size:11px; color:#475569; line-height:1.8'>
        <span style='color:#4ade80'>✅ Normal</span> — todos os sensores dentro da faixa<br>
        <span style='color:#fb923c'>⚠️ Atenção</span> — 1 sensor fora da faixa<br>
        <span style='color:#f87171'>🚨 Crítico</span> — 2 ou mais sensores fora da faixa
    </div>
    """, unsafe_allow_html=True)

with col_op:
    op_count = df_f["operacao_normal"].value_counts().reset_index()
    op_count.columns = ["Status Operacional", "Quantidade"]
    ordem   = ["✅ Normal", "⚠️ Atenção", "🚨 Crítico"]
    cores_op = {"✅ Normal": GREEN, "⚠️ Atenção": ORANGE, "🚨 Crítico": RED}
    op_count["ordem"] = op_count["Status Operacional"].map({v: i for i, v in enumerate(ordem)})
    op_count = op_count.sort_values("ordem")

    fig_op = px.bar(
        op_count, x="Status Operacional", y="Quantidade",
        color="Status Operacional",
        color_discrete_map=cores_op,
        title="Distribuição do Status Operacional",
        text="Quantidade",
    )
    fig_op.update_traces(textposition="outside", textfont_color=TEXT_CLR)
    apply_dark_theme(fig_op, height=320)
    st.plotly_chart(fig_op, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── SEÇÃO: PCA ────────────────────────────────────────────────
st.markdown('<div class="section-header">🔬 Mapa de Saúde das Máquinas (PCA)</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Cada ponto é uma leitura. A cor indica falha registrada. Os vetores mostram a influência de cada sensor nos componentes principais.</div>', unsafe_allow_html=True)

col_biplot, col_var = st.columns([3, 2])

with col_biplot:
    cor_map = {"Saudável": GREEN, "Falha": RED}
    amostra = df_f.sample(min(5000, len(df_f)), random_state=42)
    fig_bi = px.scatter(
        amostra, x="PC1", y="PC2", color="Status",
        color_discrete_map=cor_map, opacity=0.4,
        title="Biplot — PC1 vs PC2",
        hover_data={"Saude": True, "Type": True, "operacao_normal": True},
        labels={"PC1": "Componente Principal 1", "PC2": "Componente Principal 2"},
    )
    loadings     = pca.components_.T
    nomes_curtos = ["T.Ar", "T.Proc", "RPM", "Torque", "Desgaste"]
    for i, nome in enumerate(nomes_curtos):
        fig_bi.add_annotation(ax=0, ay=0, x=loadings[i,0]*3.5, y=loadings[i,1]*3.5,
                               xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowcolor=GOLD, arrowwidth=1.5)
        fig_bi.add_annotation(x=loadings[i,0]*3.9, y=loadings[i,1]*3.9,
                               text=f"<b>{nome}</b>", showarrow=False,
                               font=dict(color=GOLD, size=10))
    apply_dark_theme(fig_bi, height=420)
    st.plotly_chart(fig_bi, use_container_width=True)

with col_var:
    vals_pct   = [v * 100 for v in variancia]
    resto      = 100 - sum(vals_pct)
    fig_pie = go.Figure(go.Pie(
        labels=["PC1", "PC2", "PC3", "Descartada"],
        values=vals_pct + [resto],
        hole=0.55,
        marker_colors=[GOLD, BLUE, GREEN, "#1e2d4a"],
        textinfo="label+percent", textfont_size=12,
    ))
    fig_pie.add_annotation(
        text=f"<b>{var_acum:.1f}%</b><br><span style='font-size:10px'>preservado</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#f1f5f9"),
    )
    fig_pie.update_layout(title="Variância Explicada por Componente", showlegend=True)
    apply_dark_theme(fig_pie, height=420)
    st.plotly_chart(fig_pie, use_container_width=True)

# ── SEÇÃO: BOXPLOT + BARRAS ───────────────────────────────────
col_box, col_bar = st.columns([3, 2])

with col_box:
    st.markdown('<div class="section-header">📊 Score de Saúde por Tipo de Máquina</div>', unsafe_allow_html=True)
    fig_box = px.box(df_f, x="Type", y="Saude", color="Type",
                     color_discrete_sequence=[GOLD, BLUE, GREEN],
                     labels={"Type": "Tipo", "Saude": "Score de Saúde (%)"},
                     title="Distribuição do Score de Saúde (PCA)")
    apply_dark_theme(fig_box, height=340)
    st.plotly_chart(fig_box, use_container_width=True)

with col_bar:
    st.markdown('<div class="section-header">🚨 Falhas por Tipo</div>', unsafe_allow_html=True)
    falhas_tipo = df_f.groupby(["Type", "Status"]).size().reset_index(name="count")
    fig_bar = px.bar(falhas_tipo, x="Type", y="count", color="Status",
                     color_discrete_map={"Saudável": GREEN, "Falha": RED},
                     barmode="group", labels={"Type": "Tipo", "count": "Registros"},
                     title="Registros por Tipo e Status")
    apply_dark_theme(fig_bar, height=340)
    st.plotly_chart(fig_bar, use_container_width=True)

# ── SEÇÃO: EVOLUÇÃO TEMPORAL ──────────────────────────────────
st.markdown('<div class="section-header">📈 Evolução do Score de Saúde</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Média móvel do índice de saúde ao longo dos registros — detecta tendências de degradação antes da falha.</div>', unsafe_allow_html=True)

df_tempo = df_f.copy().reset_index(drop=True)
df_tempo["indice"]   = df_tempo.index
df_tempo["Saude_MM"] = df_tempo["Saude"].rolling(200, min_periods=1).mean()

fig_line = go.Figure()
fig_line.add_trace(go.Scatter(
    x=df_tempo["indice"], y=df_tempo["Saude_MM"],
    mode="lines", name="Saúde (média móvel)",
    line=dict(color=GOLD, width=2),
    fill="tozeroy", fillcolor="rgba(245,197,24,0.06)"
))
fig_line.add_hline(y=70, line_dash="dot", line_color=RED, opacity=0.7,
                   annotation_text="  Limite de Alerta (70%)", annotation_font_color=RED)
apply_dark_theme(fig_line, height=300)
fig_line.update_layout(xaxis_title="Nº do Registro", yaxis_title="Score de Saúde (%)", yaxis_range=[0, 105])
st.plotly_chart(fig_line, use_container_width=True)

# ── INSIGHT FINAL ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">💡 Insight Executivo — Resposta à Pergunta de Negócio</div>', unsafe_allow_html=True)

pct_normal   = (n_normal / total * 100) if total > 0 else 0
pct_critico  = (n_critico / total * 100) if total > 0 else 0

st.markdown(f"""
<div class="insight-box">
    <div class="insight-title">📌 Pergunta de Negócio (Fase 1)</div>
    <div class="insight-text" style="font-style:italic; color:#94a3b8; margin-bottom:14px">
        "Como resumir dezenas de informações geradas pelos sensores em poucos indicadores
        que permitam avaliar rapidamente a saúde das máquinas?"
    </div>
    <div class="insight-title">✅ Resposta</div>
    <div class="insight-text">
        Definimos <b style="color:#f5c518">faixas de operação normal</b> para cada um dos 5 sensores
        (temperatura do ar, temperatura do processo, rotação, torque e desgaste), calculadas a partir das
        9.661 leituras históricas de máquinas que nunca falharam.<br><br>
        Além disso, aplicamos <b style="color:#f5c518">PCA</b> para reduzir os 5 sensores a
        <b style="color:#f5c518">3 componentes principais</b>, preservando
        <b style="color:#f5c518">{var_acum:.1f}% da variância</b> dos dados.<br><br>
        <b>Resultado nos {total:,} registros analisados:</b><br>
        &nbsp;&nbsp;• <b style="color:#4ade80">{n_normal:,} leituras ({pct_normal:.1f}%)</b> dentro da faixa normal em todos os sensores<br>
        &nbsp;&nbsp;• <b style="color:#fb923c">{n_atencao:,} leituras</b> com 1 sensor fora da faixa (Atenção)<br>
        &nbsp;&nbsp;• <b style="color:#f87171">{n_critico:,} leituras ({pct_critico:.1f}%)</b> com 2+ sensores fora da faixa (Crítico)<br>
        &nbsp;&nbsp;• <b style="color:#f87171">{n_falhas} falhas reais registradas ({pct_falha:.1f}%)</b><br><br>
        <b>Conclusão para a diretoria:</b> a combinação das faixas operacionais + PCA entrega
        <b style="color:#f5c518">1 único painel</b> onde o engenheiro responde em segundos
        "está saudável?" — sem precisar analisar 5 gráficos separados.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABELA DETALHADA ──────────────────────────────────────────
with st.expander("🗂️ Ver dados detalhados (amostra de 100 registros)"):
    cols_show = cols_num + ["PC1", "PC2", "PC3", "Saude", "operacao_normal", "Status"]
    st.dataframe(
        df_f[cols_show].sample(min(100, len(df_f)), random_state=1).round(2),
        use_container_width=True, hide_index=True,
    )

st.markdown("""
<div style='text-align:center; color:#1e2d4a; font-size:11px; margin-top:30px'>
    MotorPrime · Engenharia Inteligente de Dados · Grupo 6 · Pedro · Eduardo · Adeulvado · Samuel
</div>
""", unsafe_allow_html=True)
