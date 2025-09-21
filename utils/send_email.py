import smtplib
import yaml
import os

# --- Locate config.yaml reliably ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")

EMAIL = None
PASSWORD = None
TO = None
THRESHOLD = 70  # default

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
        EMAIL = config.get("email")
        PASSWORD = config.get("password")
        TO = config.get("to")
        THRESHOLD = config.get("threshold", 70)
else:
    print(f"⚠️ Config file not found at {CONFIG_PATH}. Email alerts disabled.")


def send_alert(message: str):
    """Send alert email with the given message"""
    if not EMAIL or not PASSWORD or not TO:
        print("⚠️ Email config not loaded. Skipping alert.")
        return

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL, PASSWORD)

        subject = "🚨 Server Failure Alert"
        body = f"Subject: {subject}\n\n{message}"

        server.sendmail(EMAIL, TO, body)
        server.quit()
        print("✅ Alert email sent!")
    except Exception as e:
        print("❌ Email failed:", e)
