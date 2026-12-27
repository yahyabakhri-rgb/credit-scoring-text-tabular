"""Compatibility entry point for Streamlit Community Cloud.

The application source lives in Projet/app.py. Keeping this root entry point
allows deployments configured earlier with the old app.py path to continue
working after the repository was reorganized.
"""

from pathlib import Path
import runpy


APP_PATH = Path(__file__).resolve().parent / "Projet" / "app.py"
runpy.run_path(str(APP_PATH), run_name="__main__")
