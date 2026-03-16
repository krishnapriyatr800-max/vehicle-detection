import streamlit as st
import mysql.connector
import cv2
import ultralytics
import pytesseract
import numpy as np
from PIL import Image

st.title("🚗 Vehicle Licence Plate Detection System")

# -------------------- DATABASE CONNECTION --------------------

mydb = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root"
)

cursor = mydb.cursor()

cursor.execute("create database if not exists licence")
cursor.execute("use licence")

cursor.execute("""create table if not exists details(
                id INT PRIMARY KEY,
                name VARCHAR(20),
                phone_no BIGINT,
                city VARCHAR(20),
                licence_plate VARCHAR(20))""")

cursor.execute("""Insert ignore into details values
                (1,'krishna',34674568,'ernakulam','MH20DV2366'),
                (2,'Anand',34567889,'aluva','KN35R4533'),
                (3,'Avani',323456789,'thrissur','KL34S2004')""")

mydb.commit()

# -------------------- MODEL LOADING --------------------

model = ultralytics.YOLO('best (1).pt')

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# -------------------- IMAGE UPLOAD --------------------

uploaded_file = st.file_uploader("Upload Car Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    st.image(img, channels="BGR", caption="Uploaded Image")

    # -------------------- YOLO DETECTION --------------------

    results = model(img)[0]

    plate = None

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        plate = img[y1:y2, x1:x2]

    if plate is not None:

        st.image(plate, channels="BGR", caption="Detected Plate")

        # -------------------- OCR --------------------

        img1 = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)

        config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        text = pytesseract.image_to_string(img1, config=config)

        text = text.replace("\n", "")

        st.success(f"Detected Licence Plate: {text}")

        # -------------------- DATABASE CHECK --------------------

        cursor.execute("Select * from details where licence_plate = %s", (text,))
        result = cursor.fetchall()

        if result:
            st.subheader("Owner Details Found:")
            for i in result:
                st.write(f"ID: {i[0]}")
                st.write(f"Name: {i[1]}")
                st.write(f"Phone: {i[2]}")
                st.write(f"City: {i[3]}")
                st.write(f"Licence Plate: {i[4]}")
        else:
            st.error("No matching record found in database.")
    else:
        st.error("No licence plate detected.")