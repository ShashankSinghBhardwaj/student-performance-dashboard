import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import io, os

OUTPUT = "/mnt/user-data/outputs/Student_Performance_Dashboard.pdf"

# ── COLOUR PALETTE ─────────────────────────────────────────────────────────
BLUE       = "#1A56DB"
BLUE_LIGHT = "#BFDBFE"
NAVY       = "#0A0A0A"
GRAY       = "#6B7280"
BG         = "#F8FAFC"
WHITE      = "#FFFFFF"
RED        = "#EF4444"
GREEN      = "#10B981"
ORANGE     = "#F59E0B"
PURPLE     = "#8B5CF6"

# ── SAMPLE DATASET (500 students) ─────────────────────────────────────────
np.random.seed(42)
N = 500

attendance  = np.clip(np.random.normal(78, 12, N), 40, 100)
study_hours = np.clip(np.random.normal(5, 2, N), 1, 12)
prev_score  = np.clip(np.random.normal(68, 15, N), 20, 100)
score       = np.clip(
    0.4 * attendance + 3.5 * study_hours + 0.3 * prev_score
    + np.random.normal(0, 6, N), 20, 100)

df = pd.DataFrame({
    "Attendance (%)": attendance,
    "Study Hours/Day": study_hours,
    "Previous Score":  prev_score,
    "Final Score":     score,
    "Grade": pd.cut(score, bins=[0,40,55,70,85,100],
                    labels=["F","D","C","B","A"])
})

# ── HELPER: fig → bytes ────────────────────────────────────────────────────
def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 1 — Score Distribution (histogram)
# ══════════════════════════════════════════════════════════════════════════════
def chart_score_dist():
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor=BG)
    ax.set_facecolor(BG)
    n, bins, patches = ax.hist(df["Final Score"], bins=20,
                                color=BLUE, edgecolor=WHITE, linewidth=0.5, rwidth=0.85)
    # colour bars by grade zone
    for patch, left in zip(patches, bins[:-1]):
        if left < 40:   patch.set_facecolor(RED)
        elif left < 55: patch.set_facecolor(ORANGE)
        elif left < 70: patch.set_facecolor("#FBBF24")
        elif left < 85: patch.set_facecolor(BLUE)
        else:           patch.set_facecolor(GREEN)
    ax.axvline(df["Final Score"].mean(), color=NAVY, linewidth=1.5,
               linestyle="--", label=f"Mean: {df['Final Score'].mean():.1f}")
    ax.set_title("Final Score Distribution", fontsize=11, fontweight="bold",
                 color=NAVY, pad=8)
    ax.set_xlabel("Score", fontsize=9, color=GRAY)
    ax.set_ylabel("Number of Students", fontsize=9, color=GRAY)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#E2E8F0")
    ax.legend(fontsize=8, framealpha=0)
    fig.tight_layout()
    return fig_to_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 2 — Grade Breakdown (donut)
# ══════════════════════════════════════════════════════════════════════════════
def chart_grades():
    grade_counts = df["Grade"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4, 3.2), facecolor=BG)
    ax.set_facecolor(BG)
    wedge_colors = [RED, ORANGE, "#FBBF24", BLUE, GREEN]
    wedges, texts, autotexts = ax.pie(
        grade_counts, labels=grade_counts.index,
        autopct="%1.0f%%", startangle=140,
        colors=wedge_colors,
        wedgeprops=dict(width=0.55, edgecolor=WHITE, linewidth=1.5),
        pctdistance=0.78, labeldistance=1.12,
        textprops={"fontsize": 9, "color": NAVY})
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color(WHITE)
        at.set_fontweight("bold")
    ax.set_title("Grade Breakdown", fontsize=11, fontweight="bold",
                 color=NAVY, pad=8)
    fig.tight_layout()
    return fig_to_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 3 — Attendance vs Score (scatter)
# ══════════════════════════════════════════════════════════════════════════════
def chart_attendance_scatter():
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor=BG)
    ax.set_facecolor(BG)
    sc = ax.scatter(df["Attendance (%)"], df["Final Score"],
                    c=df["Study Hours/Day"], cmap="Blues", alpha=0.55,
                    s=18, edgecolors="none")
    m, b = np.polyfit(df["Attendance (%)"], df["Final Score"], 1)
    x_line = np.linspace(df["Attendance (%)"].min(), df["Attendance (%)"].max(), 100)
    ax.plot(x_line, m*x_line + b, color=RED, linewidth=1.8, linestyle="--",
            label=f"Trend (r={df['Attendance (%)'].corr(df['Final Score']):.2f})")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Study Hours/Day", fontsize=7.5, color=GRAY)
    cb.ax.tick_params(labelsize=7, colors=GRAY)
    ax.set_title("Attendance vs Final Score", fontsize=11, fontweight="bold",
                 color=NAVY, pad=8)
    ax.set_xlabel("Attendance (%)", fontsize=9, color=GRAY)
    ax.set_ylabel("Final Score", fontsize=9, color=GRAY)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#E2E8F0")
    ax.legend(fontsize=8, framealpha=0)
    fig.tight_layout()
    return fig_to_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 4 — Study Hours vs Score (bar bins)
# ══════════════════════════════════════════════════════════════════════════════
def chart_study_hours():
    df["Study Bin"] = pd.cut(df["Study Hours/Day"],
                              bins=[0,2,4,6,8,13],
                              labels=["<2h","2-4h","4-6h","6-8h","8h+"])
    avg = df.groupby("Study Bin", observed=True)["Final Score"].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor=BG)
    ax.set_facecolor(BG)
    bar_colors = [BLUE_LIGHT, "#93C5FD", "#60A5FA", BLUE, "#1E40AF"]
    bars = ax.bar(avg.index, avg.values, color=bar_colors,
                  edgecolor=WHITE, linewidth=0.8, width=0.6)
    for bar, val in zip(bars, avg.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8,
                color=NAVY, fontweight="bold")
    ax.set_title("Avg Score by Study Hours", fontsize=11, fontweight="bold",
                 color=NAVY, pad=8)
    ax.set_xlabel("Daily Study Hours", fontsize=9, color=GRAY)
    ax.set_ylabel("Average Final Score", fontsize=9, color=GRAY)
    ax.set_ylim(0, 105)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#E2E8F0")
    fig.tight_layout()
    return fig_to_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 5 — Correlation Heatmap
# ══════════════════════════════════════════════════════════════════════════════
def chart_heatmap():
    cols = ["Attendance (%)","Study Hours/Day","Previous Score","Final Score"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(4, 3.2), facecolor=BG)
    ax.set_facecolor(BG)
    im = ax.imshow(corr.values, cmap="Blues", vmin=0, vmax=1)
    labels = ["Attend.","Study Hrs","Prev Score","Final Score"]
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7.5,
                                                  rotation=30, ha="right", color=GRAY)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=7.5, color=GRAY)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center",
                    va="center", fontsize=8,
                    color=WHITE if corr.values[i,j] > 0.6 else NAVY,
                    fontweight="bold")
    ax.set_title("Correlation Heatmap", fontsize=11, fontweight="bold",
                 color=NAVY, pad=8)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04).ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig_to_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 6 — Top 10 vs Bottom 10 comparison (horizontal bar)
# ══════════════════════════════════════════════════════════════════════════════
def chart_top_bottom():
    top    = df.nlargest(50,"Final Score")[["Attendance (%)","Study Hours/Day","Previous Score"]].mean()
    bottom = df.nsmallest(50,"Final Score")[["Attendance (%)","Study Hours/Day","Previous Score"]].mean()
    metrics = ["Attendance\n(%)", "Study Hours\n/Day", "Previous\nScore"]
    top_vals    = [top["Attendance (%)"], top["Study Hours/Day"]*10, top["Previous Score"]]
    bottom_vals = [bottom["Attendance (%)"], bottom["Study Hours/Day"]*10, bottom["Previous Score"]]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor=BG)
    ax.set_facecolor(BG)
    width = 0.35
    ax.bar(x - width/2, top_vals,    width, label="Top 50 Students",
           color=GREEN,  edgecolor=WHITE, linewidth=0.8)
    ax.bar(x + width/2, bottom_vals, width, label="Bottom 50 Students",
           color=RED, edgecolor=WHITE, linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8.5, color=GRAY)
    ax.set_title("Top vs Bottom 50 Students", fontsize=11, fontweight="bold",
                 color=NAVY, pad=8)
    ax.set_ylabel("Value (Study Hrs ×10 for scale)", fontsize=7.5, color=GRAY)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#E2E8F0")
    ax.legend(fontsize=8, framealpha=0)
    fig.tight_layout()
    return fig_to_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  BUILD PDF
# ══════════════════════════════════════════════════════════════════════════════
W, H = A4
c = canvas.Canvas(OUTPUT, pagesize=A4)
c.setTitle("Student Performance Dashboard")
c.setAuthor("Shashank Singh Bhardwaj")

# ── PAGE 1 ─────────────────────────────────────────────────────────────────
# Header bar
c.setFillColor(colors.HexColor(BLUE))
c.rect(0, H - 28*mm, W, 28*mm, fill=1, stroke=0)

c.setFont("Helvetica-Bold", 17)
c.setFillColor(colors.white)
c.drawString(14*mm, H - 17*mm, "Student Performance Data Analysis")
c.setFont("Helvetica", 9)
c.setFillColor(colors.HexColor(BLUE_LIGHT))
c.drawString(14*mm, H - 24*mm, "Dashboard  •  500 Students  •  Shashank Singh Bhardwaj")

# KPI row
kpis = [
    ("500",   "Total Students"),
    (f"{df['Final Score'].mean():.1f}", "Avg Final Score"),
    (f"{df['Attendance (%)'].mean():.1f}%", "Avg Attendance"),
    (f"{(df['Grade']=='A').sum()}", "Grade A Students"),
]
kpi_w = (W - 28*mm) / 4
kpi_y = H - 52*mm
for i, (val, label) in enumerate(kpis):
    kx = 14*mm + i * kpi_w
    c.setFillColor(colors.HexColor("#EFF6FF"))
    c.roundRect(kx, kpi_y, kpi_w - 3*mm, 18*mm, 3, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 16)
    c.setFillColor(colors.HexColor(BLUE))
    c.drawCentredString(kx + (kpi_w - 3*mm)/2, kpi_y + 10*mm, val)
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor(GRAY))
    c.drawCentredString(kx + (kpi_w - 3*mm)/2, kpi_y + 4*mm, label)

# Row 1 charts
charts_r1 = [chart_score_dist(), chart_grades()]
cw1 = [120*mm, 75*mm]
cx = 14*mm
cy = H - 120*mm
for buf, cw in zip(charts_r1, cw1):
    img = ImageReader(buf)
    c.drawImage(img, cx, cy, width=cw, height=60*mm, preserveAspectRatio=True)
    cx += cw + 4*mm

# Row 2 charts
charts_r2 = [chart_attendance_scatter(), chart_study_hours()]
cx = 14*mm
cy = H - 188*mm
for buf in charts_r2:
    img = ImageReader(buf)
    c.drawImage(img, cx, cy, width=97*mm, height=62*mm, preserveAspectRatio=True)
    cx += 100*mm

# Row 3 charts
charts_r3 = [chart_heatmap(), chart_top_bottom()]
cw3 = [75*mm, 120*mm]
cx = 14*mm
cy = H - 258*mm
for buf, cw in zip(charts_r3, cw3):
    img = ImageReader(buf)
    c.drawImage(img, cx, cy, width=cw, height=60*mm, preserveAspectRatio=True)
    cx += cw + 4*mm

# Footer
c.setFillColor(colors.HexColor("#F1F5F9"))
c.rect(0, 0, W, 10*mm, fill=1, stroke=0)
c.setFont("Helvetica", 7.5)
c.setFillColor(colors.HexColor(GRAY))
c.drawCentredString(W/2, 3.5*mm,
    "Student Performance Dashboard  •  Shashank Singh Bhardwaj  •  pubdashashank@gmail.com")

c.save()
print("Saved →", OUTPUT)
