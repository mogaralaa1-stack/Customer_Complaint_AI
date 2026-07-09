from flask import Flask, render_template, request
import os
import pickle
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ---------------- CONFIG ---------------- #

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- LOAD MODEL ---------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

classifier_path = os.path.join(BASE_DIR, "models", "classifier.pkl")
vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

with open(classifier_path, "rb") as f:
    classifier = pickle.load(f)

with open(vectorizer_path, "rb") as f:
    vectorizer = pickle.load(f)

# ---------------- SMART RESPONSE ---------------- #

def generate_response(complaint):

    complaint = complaint.lower()

    # Damaged Product
    if any(word in complaint for word in
           ["damaged", "damage", "broken", "crack", "cracked"]):

        return """
We're sorry your product arrived damaged.

Please upload one clear photo of the damaged product.

After verification our support team will:

✔ Inspect the damaged item
✔ Process a replacement or refund
✔ Contact you within 24 hours
"""

    # Delivery Delay
    elif any(word in complaint for word in
             ["late", "delay", "delayed",
              "not arrived", "not came",
              "never arrived", "didn't arrive"]):

        return """
We're sorry your order has not arrived yet.

Please provide the following details:

• Order ID
• Expected Delivery Date
• Phone Number
• Email Address

Our support team will:

✔ Check your shipment status
✔ Contact the delivery partner
✔ Update you within 24 hours

If your package is confirmed lost, we'll arrange a replacement or full refund.
"""

    # Wrong Item
    elif any(word in complaint for word in
             ["wrong item", "incorrect item", "wrong product"]):

        return """
We're sorry you received the wrong item.

Our support team will arrange a replacement as soon as possible.
"""

    # Refund
    elif "refund" in complaint:

        return """
Your refund request has been received.

Refunds are processed within 5–7 business days.
"""

    # Payment
    elif "payment" in complaint:

        return """
Please provide:

• Transaction ID
• Payment Screenshot

Our finance team will verify your payment shortly.
"""

    else:

        return """
Thank you for contacting Customer Support.

Our support team will review your complaint and contact you soon.
"""

# ---------------- HOME ---------------- #

@app.route("/")
def home():

    return render_template(
        "index.html",
        prediction=None,
        issue=None,
        filename=None,
        show_upload=False,
        show_delivery_form=False,
        thank_you=False
    )

# ---------------- PREDICT ---------------- #

@app.route("/predict", methods=["POST"])
def predict():

    complaint = request.form["complaint"]

    complaint_vector = vectorizer.transform([complaint])

    # FIXED HERE
    prediction = classifier.predict(complaint_vector)[0]

    issue = generate_response(complaint)

    complaint_lower = complaint.lower()

    show_upload = any(
        word in complaint_lower
        for word in ["damaged", "damage", "broken", "crack", "cracked"]
    )

    show_delivery_form = any(
        word in complaint_lower
        for word in [
            "late",
            "delay",
            "delayed",
            "not arrived",
            "not came",
            "never arrived",
            "didn't arrive",
        ]
    )

    return render_template(
        "index.html",
        prediction=prediction,
        complaint=complaint,
        issue=issue,
        filename=None,
        show_upload=show_upload,
        show_delivery_form=show_delivery_form,
        thank_you=False
    )

# ---------------- IMAGE UPLOAD ---------------- #

@app.route("/upload", methods=["POST"])
def upload():

    complaint = request.form["complaint"]

    photo = request.files["photo"]

    filename = secure_filename(photo.filename)

    photo.save(
        os.path.join(app.config["UPLOAD_FOLDER"], filename)
    )

    issue = """
✅ Image uploaded successfully.

Our support team has received your damaged product image.

We will verify the image and process your refund or replacement within 24 hours.

🙏 Thank you for visiting our Customer Complaint Portal.
"""

    return render_template(
        "index.html",
        prediction="Damaged Product",
        complaint=complaint,
        issue=issue,
        filename=filename,
        show_upload=False,
        show_delivery_form=False,
        thank_you=True
    )

# ---------------- DELIVERY DETAILS ---------------- #

@app.route("/delivery_details", methods=["POST"])
def delivery_details():

    order_id = request.form["order_id"]
    delivery_date = request.form["delivery_date"]
    phone = request.form["phone"]
    email = request.form["email"]

    issue = f"""
✅ Complaint Submitted Successfully

Order ID: {order_id}

Expected Delivery Date: {delivery_date}

Phone Number: {phone}

Email Address: {email}

Our support team has received your complaint.

We'll contact the courier partner and update you within 24 hours.

🙏 Thank you for visiting our Customer Complaint Portal.
"""

    return render_template(
        "index.html",
        prediction="Delivery",
        complaint="Delivery Delay",
        issue=issue,
        filename=None,
        show_upload=False,
        show_delivery_form=False,
        thank_you=True
    )

# ---------------- RUN APP ---------------- #

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
    