Smart Prioritized Lead Extractor
This project is a prototype tool that helps prioritize and organize business leads using a hybrid scoring mechanism (combining rule-based logic with a simple machine learning model).
It was developed as part of a private equity sourcing challenge.

Features
Load dummy leads from dummy_leads.csv
Score leads based on:
Role/keyword match
Geographic focus (USA, Canada, UK, France)
Machine learning (Random Forest) trained on synthetic data

Visualize results:
Color-coded lead table
Score distribution pie chart
Export results to CSV

Installation
1. Clone the repository
git clone https://github.com/your-username/smart-prioritized-leads.git
cd smart-prioritized-leads
2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate      # Windows
3. Install dependencies
For dummy CSV mode:
pip install -r requirements.txt
How to Run (Dummy CSV Mode)
Make sure dummy_leads.csv is in the project folder.
streamlit run app.py
Then open the local Streamlit URL shown in the terminal.

