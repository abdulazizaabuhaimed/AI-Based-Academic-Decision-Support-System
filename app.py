import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb
import streamlit.components.v1 as components


# =========================
# LOAD MODEL AND DATA
# =========================

model = joblib.load(
    "student_risk_model.pkl"
)

student_data = pd.read_csv(
    "student_database.csv"
)

student_data["Student_ID"] = student_data["Student_ID"].astype(str)


# =========================
# PAGE SETTINGS
# =========================

st.set_page_config(
    page_title="Student Risk Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Risk Prediction System")

st.write(
    "Enter the Student ID to check the student's academic risk status."
)

student_id = st.text_input("Student ID")


# =========================
# SMALL RULE-BASED AI AGENT
# =========================

def recommendation_agent(feature):

    rules = {
        "G1": "Review first-period topics and seek academic support to improve performance.",

        "G2": "Focus on improving second-period grades through additional study and academic support.",

        "failures": "Consider additional tutoring and regular academic follow-up.",

        "absences": "Improve class attendance and reduce unnecessary absences.",

        "studytime": "Increase weekly study time and follow a consistent study schedule.",

        "goout": "Balance social activities with study responsibilities.",

        "freetime": "Use free time more effectively for studying and academic activities.",

        "Walc": "Reduce weekend alcohol consumption and maintain healthier habits.",

        "Dalc": "Reduce workday alcohol consumption to support academic performance.",

        "health": "Pay attention to health and seek appropriate support when needed.",

        "traveltime": "Plan travel time carefully to avoid affecting attendance and study time.",

        "famrel": "Seek family support and maintain a supportive study environment.",

        "Fedu": "Encourage additional academic support and guidance at home.",

        "Medu": "Encourage additional academic support and guidance at home."
    }

    return rules.get(
        feature,
        "Consider additional academic support and regular follow-up."
    )


# =========================
# CHECK STUDENT
# =========================

if st.button("Check Student"):

    if student_id in student_data["Student_ID"].values:

        student = student_data[
            student_data["Student_ID"] == student_id
        ].iloc[0]

        # Prepare student features
        features = student.drop(
            ["Student_ID", "Actual_Risk"]
        ).to_frame().T

        features = features.astype(float)


        # =========================
        # MODEL PREDICTION
        # =========================

        risk_probability = model.predict_proba(features)[0][1]

        predicted_risk = model.predict(features)[0]


        # =========================
        # STUDENT RESULT
        # =========================

        st.subheader("Student Result")

        st.write(f"Student ID: {student_id}")

        st.write(
            f"Risk Probability: {risk_probability * 100:.1f}%"
        )

        # Used later for Print Result
        reasons_list = []
        recommendations_list = []


        # =========================
        # AT RISK
        # =========================

        if predicted_risk == 1:

            st.error("⚠️ At Risk")

            status = "At Risk"


            # =========================
            # SHAP VALUES
            # =========================

            dmatrix = xgb.DMatrix(
                features,
                feature_names=features.columns.tolist()
            )

            shap_values = model.get_booster().predict(
                dmatrix,
                pred_contribs=True
            )

            feature_impact = pd.DataFrame({
                "Feature": features.columns,
                "SHAP Value": shap_values[0][:-1]
            })


            # =========================
            # TOP 3 RISK FACTORS
            # =========================

            # Only positive SHAP values are selected
            # because they increase the predicted risk.

            risk_features = feature_impact[
                feature_impact["SHAP Value"] > 0
            ].sort_values(
                by="SHAP Value",
                ascending=False
            ).head(3)


            # =========================
            # FRIENDLY FEATURE NAMES
            # =========================

            feature_names = {
                "G1": "First Period Grade (G1)",
                "G2": "Second Period Grade (G2)",
                "failures": "Number of Past Class Failures",
                "absences": "Number of Absences",
                "studytime": "Weekly Study Time",
                "goout": "Going Out with Friends",
                "freetime": "Free Time",
                "Walc": "Weekend Alcohol Consumption",
                "Dalc": "Workday Alcohol Consumption",
                "health": "Current Health Status",
                "traveltime": "Home to School Travel Time",
                "famrel": "Quality of Family Relationships",
                "Fedu": "Father Education",
                "Medu": "Mother Education"
            }


            # =========================
            # REASONS
            # =========================

            st.subheader("Reasons:")

            for feature in risk_features["Feature"]:

                display_name = feature_names.get(
                    feature,
                    feature
                )

                reasons_list.append(display_name)

                st.write(f"• {display_name}")


            # =========================
            # RULE-BASED AI AGENT
            # RECOMMENDATIONS
            # =========================

            st.subheader("Recommendations:")

            for feature in risk_features["Feature"]:

                advice = recommendation_agent(feature)

                recommendations_list.append(advice)

                st.write(f"• {advice}")


        # =========================
        # NOT AT RISK
        # =========================

        else:

            st.success("✅ Not At Risk")

            status = "Not At Risk"


        # =========================
        # PRINT REPORT
        # =========================

        reasons_html = "".join(
            f"<li>{reason}</li>"
            for reason in reasons_list
        )

        recommendations_html = "".join(
            f"<li>{recommendation}</li>"
            for recommendation in recommendations_list
        )


        # If student is At Risk,
        # include Reasons and Recommendations.

        if predicted_risk == 1:

            extra_information = f"""
                <h3>Reasons</h3>

                <ul>
                    {reasons_html}
                </ul>

                <h3>Recommendations</h3>

                <ul>
                    {recommendations_html}
                </ul>
            """

        else:

            extra_information = ""


        # =========================
        # PRINT PAGE
        # =========================

        print_html = f"""
        <html>

        <head>

            <script>

                function printReport() {{

                    var printWindow = window.open(
                        '',
                        '',
                        'width=900,height=700'
                    );

                    printWindow.document.write(`

                        <html>

                        <head>

                            <title>
                                Student Risk Report
                            </title>

                            <style>

                                body {{
                                    font-family: Arial, sans-serif;
                                    padding: 40px;
                                }}

                                h1 {{
                                    text-align: center;
                                }}

                                .result {{
                                    margin-top: 30px;
                                    line-height: 1.8;
                                }}

                                h3 {{
                                    margin-top: 25px;
                                }}

                            </style>

                        </head>

                        <body>

                            <h1>
                                Student Risk Prediction Report
                            </h1>

                            <div class="result">

                                <p>
                                    <strong>Student ID:</strong>
                                    {student_id}
                                </p>

                                <p>
                                    <strong>Risk Probability:</strong>
                                    {risk_probability * 100:.1f}%
                                </p>

                                <p>
                                    <strong>Status:</strong>
                                    {status}
                                </p>

                                {extra_information}

                            </div>

                        </body>

                        </html>

                    `);

                    printWindow.document.close();

                    printWindow.focus();

                    printWindow.print();

                }}

            </script>

        </head>


        <body>

            <button

                onclick="printReport()"

                style="
                    background-color: #262730;
                    color: white;
                    border: none;
                    padding: 10px 20px;
                    border-radius: 8px;
                    cursor: pointer;
                    font-size: 16px;
                "

            >

                🖨️ Print Result

            </button>

        </body>

        </html>
        """


        components.html(
            print_html,
            height=70
        )


    # =========================
    # STUDENT NOT FOUND
    # =========================

    else:

        st.warning("Student ID not found.")