AI Vocal Scoring - Full (Streamlit)
==================================

This project is an improved version of the demo: it supports in-browser recording (if the package is installed),
and uses CREPE for pitch detection if available (fallback to librosa.pyin otherwise).

How to run (local):
-------------------
1. Python 3.8+ recommended.
2. Create and activate virtualenv.
   python -m venv venv
   source venv/bin/activate   (Linux/Mac) or venv\Scripts\activate (Windows)
3. Install requirements (may take time because crepe/tensorflow):
   pip install -r requirements.txt
4. Run:
   streamlit run app.py
5. Open http://localhost:8501

Notes:
- CREPE and tensorflow installation may be heavy on Windows; consider using Linux server or Streamlit Cloud with appropriate packages.
- If streamlit-audiorecorder isn't available, the app gracefully asks for file upload instead of recording.
- For production: add authentication, use secure cloud storage, and obtain consent for recording students' voices.