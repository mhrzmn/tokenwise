"""Demo package."""
try:
    from .app import create_demo
except ImportError:
    create_demo = None  # gradio not installed
try:
    from .web_demo import app as web_app, run as web_run
except ImportError:
    web_app = None
    web_run = None
