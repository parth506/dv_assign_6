import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Healthcare Analytics Dashboard", layout="wide")

COLORWAY = [
	"#00E5FF",
	"#FFB703",
	"#80ED99",
	"#FF4D6D",
	"#B388EB",
	"#64DFDF",
	"#FFD166",
	"#4CC9F0",
]

GENDER_COLOR_MAP = {
	"Male": "#4CC9F0",
	"Female": "#FF4D6D",
}

ADMISSION_COLOR_MAP = {
	"Emergency": "#FF4D6D",
	"Urgent": "#FFB703",
	"Elective": "#80ED99",
}


def apply_high_contrast_theme() -> None:
	px.defaults.color_discrete_sequence = COLORWAY
	st.markdown(
		"""
		<style>
			.stApp {
				background: linear-gradient(135deg, #000000 0%, #0b0b0b 50%, #121212 100%);
				color: #f5f7fa;
			}
			.stMetric {
				background-color: rgba(20, 20, 20, 0.9);
				border: 1px solid #2c2c2c;
				border-radius: 10px;
				padding: 6px 10px;
			}
			.stMarkdown, .stCaption, .stSubheader, h1, h2, h3 {
				color: #f5f7fa;
			}
		</style>
		""",
		unsafe_allow_html=True,
	)


def style_figure(fig: go.Figure) -> go.Figure:
	fig.update_layout(
		template="plotly_dark",
		colorway=COLORWAY,
		paper_bgcolor="rgba(12,12,12,0.95)",
		plot_bgcolor="#111111",
		font=dict(color="#f1f5f9"),
		title_font=dict(color="#ffffff", size=18),
		xaxis=dict(gridcolor="#2a2a2a", zerolinecolor="#3a3a3a"),
		yaxis=dict(gridcolor="#2a2a2a", zerolinecolor="#3a3a3a"),
		legend=dict(bgcolor="rgba(0,0,0,0.5)", bordercolor="#2a2a2a", borderwidth=1),
	)
	return fig


def add_reference_line(fig: go.Figure, y_value: float, label: str, color: str = "#BDBDBD") -> go.Figure:
	fig.add_hline(
		y=y_value,
		line_dash="dash",
		line_width=1.5,
		line_color=color,
		annotation_text=label,
		annotation_position="top left",
	)
	return fig


@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
	df = pd.read_csv(file_path)

	df["Date of Admission"] = pd.to_datetime(df["Date of Admission"], errors="coerce")
	df["Discharge Date"] = pd.to_datetime(df["Discharge Date"], errors="coerce")
	df["Billing Amount"] = pd.to_numeric(df["Billing Amount"], errors="coerce")
	df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

	# Length of stay in days, clipped at 0 to avoid negative noise.
	df["Length of Stay"] = (df["Discharge Date"] - df["Date of Admission"]).dt.days
	df["Length of Stay"] = df["Length of Stay"].clip(lower=0)

	age_bins = [0, 18, 35, 50, 65, 120]
	age_labels = ["0-18", "19-35", "36-50", "51-65", "66+"]
	df["Age Group"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels, include_lowest=True)

	df["Admission Month"] = df["Date of Admission"].dt.to_period("M").astype(str)
	df["Admission YearMonth"] = df["Date of Admission"].dt.to_period("M").dt.to_timestamp()

	return df.dropna(subset=["Date of Admission", "Billing Amount", "Age", "Length of Stay"])


def iqr_outlier_count(series: pd.Series) -> int:
	q1 = series.quantile(0.25)
	q3 = series.quantile(0.75)
	iqr = q3 - q1
	low = q1 - 1.5 * iqr
	high = q3 + 1.5 * iqr
	return int(((series < low) | (series > high)).sum())


def interpret_corr(corr: float) -> str:
	abs_corr = abs(corr)
	if abs_corr >= 0.7:
		strength = "strong"
	elif abs_corr >= 0.4:
		strength = "moderate"
	elif abs_corr >= 0.2:
		strength = "weak"
	else:
		strength = "very weak"

	direction = "positive" if corr >= 0 else "negative"
	return f"{strength} {direction} relationship (r = {corr:.3f})"


def insights_text(df: pd.DataFrame) -> list[str]:
	age_group_top = (
		df["Age Group"].value_counts(dropna=True).idxmax()
		if not df["Age Group"].dropna().empty
		else "N/A"
	)

	gender_pct = df["Gender"].value_counts(normalize=True) * 100
	if gender_pct.empty:
		gender_line = "No gender data available."
	else:
		max_gender = gender_pct.idxmax()
		diff = gender_pct.max() - gender_pct.min()
		imbalance_flag = "noticeable" if diff > 5 else "not significant"
		gender_line = (
			f"{max_gender} has the highest share ({gender_pct.max():.1f}%). "
			f"Imbalance is {imbalance_flag} (gap {diff:.1f}%)."
		)

	common_condition = df["Medical Condition"].value_counts().idxmax()

	highest_avg_condition = (
		df.groupby("Medical Condition")["Billing Amount"].mean().sort_values(ascending=False).index[0]
	)

	los_by_type = df.groupby("Admission Type")["Length of Stay"].mean().sort_values(ascending=False)
	emergency_los = los_by_type.get("Emergency", np.nan)
	overall_los = df["Length of Stay"].mean()
	emergency_line = (
		f"Emergency average LOS is {emergency_los:.2f} days vs overall {overall_los:.2f} days."
		if pd.notna(emergency_los)
		else "Emergency category not present in the filtered data."
	)

	insurance_total = df.groupby("Insurance Provider")["Billing Amount"].sum().sort_values(ascending=False)
	top_insurance = insurance_total.index[0]

	corr_age_billing = df[["Age", "Billing Amount"]].corr().iloc[0, 1]

	top_doctor = df["Doctor"].value_counts().idxmax()

	variability_by_type = df.groupby("Admission Type")["Billing Amount"].std().sort_values(ascending=False)
	top_variability_type = variability_by_type.index[0]

	billing_outliers = iqr_outlier_count(df["Billing Amount"])
	los_outliers = iqr_outlier_count(df["Length of Stay"])

	return [
		f"1. Age group contributing the most admissions: {age_group_top}.",
		f"2. Gender imbalance: {gender_line}",
		f"3. Most common medical condition: {common_condition}.",
		f"4. Condition with highest average billing: {highest_avg_condition}.",
		f"5. Do emergency admissions result in longer stays? {emergency_line}",
		f"6. Insurance provider with highest total billing: {top_insurance}.",
		f"7. Age vs Billing relationship: {interpret_corr(corr_age_billing)}.",
		f"8. Doctor handling maximum patients: {top_doctor}.",
		f"9. Admission type with highest billing variability: {top_variability_type}.",
		f"10. Outliers detected: Billing Amount = {billing_outliers}, Length of Stay = {los_outliers}.",
	]


def main() -> None:
	apply_high_contrast_theme()

	st.title("Interactive Healthcare Dashboard")
	st.caption("20 required visualizations + 10 insight answers")

	data_file = Path(__file__).resolve().parent / "healthcare_dataset.csv"
	df = load_data(str(data_file))

	with st.sidebar:
		st.header("Filters")

		min_date = df["Date of Admission"].min().date()
		max_date = df["Date of Admission"].max().date()

		date_range = st.date_input(
			"Admission Date Range",
			value=(min_date, max_date),
			min_value=min_date,
			max_value=max_date,
		)
		if isinstance(date_range, tuple) and len(date_range) == 2:
			start_date, end_date = date_range
		else:
			start_date, end_date = min_date, max_date

		gender_filter = st.multiselect(
			"Gender",
			sorted(df["Gender"].dropna().unique().tolist()),
			default=sorted(df["Gender"].dropna().unique().tolist()),
		)
		admission_filter = st.multiselect(
			"Admission Type",
			sorted(df["Admission Type"].dropna().unique().tolist()),
			default=sorted(df["Admission Type"].dropna().unique().tolist()),
		)
		condition_filter = st.multiselect(
			"Medical Condition",
			sorted(df["Medical Condition"].dropna().unique().tolist()),
			default=sorted(df["Medical Condition"].dropna().unique().tolist()),
		)
		insurance_filter = st.multiselect(
			"Insurance Provider",
			sorted(df["Insurance Provider"].dropna().unique().tolist()),
			default=sorted(df["Insurance Provider"].dropna().unique().tolist()),
		)

		doctor_top_n = st.slider("Top Doctors to Display", min_value=5, max_value=50, value=20)
		medication_top_n = st.slider("Top Medications to Display", min_value=3, max_value=20, value=10)
		monthly_view = st.selectbox("Monthly Trend Chart Type", ["Line", "Area"])

	filtered = df[
		(df["Date of Admission"].dt.date >= start_date)
		& (df["Date of Admission"].dt.date <= end_date)
		& (df["Gender"].isin(gender_filter))
		& (df["Admission Type"].isin(admission_filter))
		& (df["Medical Condition"].isin(condition_filter))
		& (df["Insurance Provider"].isin(insurance_filter))
	].copy()

	if filtered.empty:
		st.warning("No records match the selected filters. Please broaden the filters.")
		return

	st.subheader("Dataset Snapshot")
	c1, c2, c3, c4 = st.columns(4)
	c1.metric("Records", f"{len(filtered):,}")
	c2.metric("Avg Age", f"{filtered['Age'].mean():.1f}")
	c3.metric("Avg Billing", f"{filtered['Billing Amount'].mean():,.2f}")
	c4.metric("Avg Length of Stay", f"{filtered['Length of Stay'].mean():.2f} days")

	tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
		[
			"Demographics",
			"Admissions",
			"LOS Analysis",
			"Billing Analysis",
			"Providers & Conditions",
			"Correlation & Insights",
		]
	)

	with tab1:
		st.markdown("### 1) Distribution of Age")
		fig1 = px.histogram(filtered, x="Age", nbins=25, title="Age Distribution")
		st.plotly_chart(style_figure(fig1), width="stretch")

		st.markdown("### 2) Distribution of Gender")
		gender_counts = filtered["Gender"].value_counts().reset_index()
		gender_counts.columns = ["Gender", "Count"]
		fig2 = px.bar(
			gender_counts,
			x="Gender",
			y="Count",
			color="Gender",
			color_discrete_map=GENDER_COLOR_MAP,
			text="Count",
			title="Gender Distribution",
		)
		st.plotly_chart(style_figure(fig2), width="stretch")

		st.markdown("### 3) Distribution of Blood Types")
		blood_counts = filtered["Blood Type"].value_counts().reset_index()
		blood_counts.columns = ["Blood Type", "Count"]
		blood_counts = blood_counts.sort_values("Count", ascending=False)
		fig3 = px.bar(
			blood_counts,
			x="Blood Type",
			y="Count",
			text="Count",
			color="Blood Type",
			title="Blood Type Distribution",
		)
		st.plotly_chart(style_figure(fig3), width="stretch")

		st.markdown("### 4) Age Groups across Gender")
		age_gender = filtered.groupby(["Age Group", "Gender"], observed=True).size().reset_index(name="Count")
		fig4 = px.bar(
			age_gender,
			x="Age Group",
			y="Count",
			color="Gender",
			color_discrete_map=GENDER_COLOR_MAP,
			barmode="group",
			category_orders={"Age Group": ["0-18", "19-35", "36-50", "51-65", "66+"]},
			text="Count",
			title="Age Group by Gender",
		)
		st.plotly_chart(style_figure(fig4), width="stretch")

	with tab2:
		st.markdown("### 5) Number of Admissions over Time")
		daily_adm = filtered.groupby("Date of Admission").size().reset_index(name="Admissions")
		fig5 = px.line(daily_adm, x="Date of Admission", y="Admissions", title="Daily Admissions")
		st.plotly_chart(style_figure(fig5), width="stretch")

		st.markdown("### 6) Monthly Trend of Admissions")
		monthly_adm = filtered.groupby("Admission YearMonth").size().reset_index(name="Admissions")
		if monthly_view == "Area":
			fig6 = px.area(monthly_adm, x="Admission YearMonth", y="Admissions", title="Monthly Admissions Trend")
		else:
			fig6 = px.line(monthly_adm, x="Admission YearMonth", y="Admissions", title="Monthly Admissions Trend")
		st.plotly_chart(style_figure(fig6), width="stretch")

		st.markdown("### 7) Distribution of Admission Types")
		adm_type_counts = filtered["Admission Type"].value_counts().reset_index()
		adm_type_counts.columns = ["Admission Type", "Count"]
		fig7 = px.bar(
			adm_type_counts,
			x="Admission Type",
			y="Count",
			color="Admission Type",
			color_discrete_map=ADMISSION_COLOR_MAP,
			text="Count",
			title="Admission Type Distribution",
		)
		st.plotly_chart(style_figure(fig7), width="stretch")

		st.markdown("### 8) Admission Type across Months (Stacked)")
		adm_month_type = filtered.groupby(["Admission Month", "Admission Type"]).size().reset_index(name="Count")
		fig8 = px.bar(
			adm_month_type,
			x="Admission Month",
			y="Count",
			color="Admission Type",
			color_discrete_map=ADMISSION_COLOR_MAP,
			barmode="stack",
			title="Monthly Admission Type Mix",
		)
		fig8.update_layout(xaxis_tickangle=-45)
		st.plotly_chart(style_figure(fig8), width="stretch")

	with tab3:
		st.markdown("### 9) Length of Stay Distribution")
		fig9 = px.histogram(filtered, x="Length of Stay", nbins=30, title="Length of Stay Distribution")
		st.plotly_chart(style_figure(fig9), width="stretch")

		st.markdown("### 10) Length of Stay by Admission Type")
		fig10 = px.box(
			filtered,
			x="Admission Type",
			y="Length of Stay",
			color="Admission Type",
			color_discrete_map=ADMISSION_COLOR_MAP,
			title="Length of Stay across Admission Types",
			points="outliers",
		)
		fig10 = add_reference_line(fig10, filtered["Length of Stay"].mean(), "Overall Mean LOS")
		st.plotly_chart(style_figure(fig10), width="stretch")

		st.markdown("### 11) Length of Stay by Medical Condition")
		fig11 = px.box(
			filtered,
			x="Medical Condition",
			y="Length of Stay",
			color="Medical Condition",
			title="Length of Stay across Medical Conditions",
			points="outliers",
		)
		fig11.update_layout(xaxis_tickangle=-30)
		fig11 = add_reference_line(fig11, filtered["Length of Stay"].mean(), "Overall Mean LOS")
		st.plotly_chart(style_figure(fig11), width="stretch")

	with tab4:
		st.markdown("### 12) Billing Amount Distribution")
		fig12 = px.histogram(filtered, x="Billing Amount", nbins=30, title="Billing Amount Distribution")
		st.plotly_chart(style_figure(fig12), width="stretch")

		st.markdown("### 13) Billing Amount by Insurance Provider")
		fig13 = px.box(
			filtered,
			x="Insurance Provider",
			y="Billing Amount",
			color="Insurance Provider",
			title="Billing across Insurance Providers",
			points="outliers",
		)
		fig13.update_layout(xaxis_tickangle=-30)
		fig13 = add_reference_line(fig13, filtered["Billing Amount"].mean(), "Overall Mean Billing")
		st.plotly_chart(style_figure(fig13), width="stretch")

		st.markdown("### 14) Average Billing per Medical Condition")
		avg_bill_condition = filtered.groupby("Medical Condition")["Billing Amount"].mean().reset_index()
		avg_bill_condition = avg_bill_condition.sort_values("Billing Amount", ascending=False)
		fig14 = px.bar(
			avg_bill_condition,
			x="Medical Condition",
			y="Billing Amount",
			text="Billing Amount",
			color="Medical Condition",
			title="Average Billing by Medical Condition",
		)
		fig14.update_layout(xaxis_tickangle=-30)
		st.plotly_chart(style_figure(fig14), width="stretch")

		st.markdown("### 15) Billing by Admission Type (Violin)")
		fig15 = px.violin(
			filtered,
			x="Admission Type",
			y="Billing Amount",
			color="Admission Type",
			color_discrete_map=ADMISSION_COLOR_MAP,
			box=True,
			points="outliers",
			title="Billing Distribution across Admission Types",
		)
		fig15 = add_reference_line(fig15, filtered["Billing Amount"].mean(), "Overall Mean Billing")
		st.plotly_chart(style_figure(fig15), width="stretch")

	with tab5:
		st.markdown("### 16) Number of Patients per Doctor")
		top_doctors = filtered["Doctor"].value_counts().head(doctor_top_n).reset_index()
		top_doctors.columns = ["Doctor", "Patients"]
		top_doctors = top_doctors.sort_values("Patients", ascending=True)
		fig16 = px.bar(
			top_doctors,
			x="Patients",
			y="Doctor",
			orientation="h",
			text="Patients",
			title="Patients Handled by Doctor",
		)
		st.plotly_chart(style_figure(fig16), width="stretch")

		st.markdown("### 17) Frequency of Medical Conditions")
		cond_counts = filtered["Medical Condition"].value_counts().reset_index()
		cond_counts.columns = ["Medical Condition", "Count"]
		cond_counts = cond_counts.sort_values("Count", ascending=False)
		fig17 = px.bar(
			cond_counts,
			x="Medical Condition",
			y="Count",
			text="Count",
			color="Medical Condition",
			title="Condition Frequency",
		)
		fig17.update_layout(xaxis_tickangle=-30)
		st.plotly_chart(style_figure(fig17), width="stretch")

		st.markdown("### 18) Frequency of Medication Usage")
		med_counts = filtered["Medication"].value_counts().head(medication_top_n).reset_index()
		med_counts.columns = ["Medication", "Count"]
		med_counts = med_counts.sort_values("Count", ascending=False)
		fig18 = px.bar(
			med_counts,
			x="Medication",
			y="Count",
			text="Count",
			color="Medication",
			title="Medication Frequency",
		)
		st.plotly_chart(style_figure(fig18), width="stretch")

	with tab6:
		st.markdown("### 19) Correlation Heatmap (Age, Billing Amount, Length of Stay)")
		corr_df = filtered[["Age", "Billing Amount", "Length of Stay"]].corr()
		heat = go.Figure(
			data=go.Heatmap(
				z=corr_df.values,
				x=corr_df.columns,
				y=corr_df.index,
				colorscale="Tealrose",
				zmin=-1,
				zmax=1,
				text=np.round(corr_df.values, 3),
				texttemplate="%{text}",
			)
		)
		heat.update_layout(title="Correlation Heatmap")
		st.plotly_chart(style_figure(heat), width="stretch")

		st.markdown("### 20) Scatter: Age vs Billing Amount")
		scatter = px.scatter(
			filtered,
			x="Age",
			y="Billing Amount",
			color="Admission Type",
			color_discrete_map=ADMISSION_COLOR_MAP,
			hover_data=["Medical Condition", "Insurance Provider", "Length of Stay"],
			title="Age vs Billing Amount",
			opacity=0.7,
		)

		x = filtered["Age"].values
		y = filtered["Billing Amount"].values
		slope, intercept = np.polyfit(x, y, 1)
		x_line = np.linspace(x.min(), x.max(), 100)
		y_line = slope * x_line + intercept
		scatter.add_trace(
			go.Scatter(x=x_line, y=y_line, mode="lines", name="Trend Line", line=dict(color="#FFFFFF", width=2))
		)
		st.plotly_chart(style_figure(scatter), width="stretch")

		corr_age_bill = np.corrcoef(x, y)[0, 1]
		st.info(f"Age-Billing analysis: {interpret_corr(corr_age_bill)}")

		st.markdown("### Insight-Based Answers")
		for line in insights_text(filtered):
			st.write(line)


if __name__ == "__main__":
	main()
