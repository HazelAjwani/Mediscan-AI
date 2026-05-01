"""
Entry point for the MediScan AI web application.

    python run.py                 # development (hot-reload)
    gunicorn "run:app" -w 2       # production (gunicorn workers)

The app must be launched from the project root so that relative imports
inside backend/ and the sys.path insertion in backend/app.py work correctly.
"""

from backend.app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=True,
    )
