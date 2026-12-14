# AI-Based Academic Decision Support System

Graduation Project, College of Computer and Information Sciences, Majmaah University (2026)

The system predicts whether a student is **At Risk** (final grade G3 below 10) or **Not At Risk**, explains the prediction with **SHAP**, and gives the academic advisor one recommendation for each of the top three reasons through a small rule-based AI agent. The advisor uses it from a **Streamlit** interface.

**Supervisor:** Ahsan Ahmed

**Team:** Nawaf Alsnaidi, Rayan Almahmoud, Mohammed Aldahash, Osama Alkhudhiri, Abdulaziz Abuhaimed

## Files

| File | Description |
|---|---|
| `Model_Comparison.ipynb` | Full notebook: data preparation, the 11 models, results chart, SHAP charts, student database, and saving the selected XGBoost model |
| `train_model.py` | Trains the selected XGBoost model and creates `student_risk_model.pkl` and `student_database.csv` |
| `app.py` | Streamlit interface and the rule-based AI agent (`recommendation_agent`) |
| `student-mat.csv` | UCI Student Performance dataset, Mathematics (395 students) |
| `student-por.csv` | UCI Student Performance dataset, Portuguese (649 students) |
| `student.txt` | Description of the dataset attributes (from the UCI repository) |
| `student_database.sql` | The project data as an SQL database: `raw_students` (1,044 UCI records with the risk label), `student_database` (the Student IDs and 41 encoded features used by the interface), and `model_results` (test results of the 11 models) |
| `requirements.txt` | Python libraries used in the project |

## How to run

1. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Create the model and the student database:
   ```bash
   python train_model.py
   ```
   This creates `student_risk_model.pkl` and `student_database.csv`. Running the full notebook creates the same two files.
3. Start the interface:
   ```bash
   streamlit run app.py
   ```
   Enter a Student ID, for example `20230022` (At Risk) or `20260032` (Not At Risk).

## SQL database

`student_database.sql` holds the same data as SQL. It is an extra copy: the interface still reads `student_database.csv`. To load it into SQLite:

```bash
sqlite3 student_risk.db < student_database.sql
```

## Results (XGBoost Baseline, 261 test students)

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 0.920 | 0.860 | 0.754 | 0.804 |

## Dataset

P. Cortez, "Student Performance," UCI Machine Learning Repository, 2008. https://doi.org/10.24432/C5TG7T
