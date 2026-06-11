import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image


model = tf.keras.models.load_model("crop_disease_model.keras")


class_names = [

"Pepper__bell___Bacterial_spot",
"Pepper__bell___healthy",

"Potato___Early_blight",
"Potato___healthy",
"Potato___Late_blight",

"Tomato_Bacterial_spot",
"Tomato_Early_blight",
"Tomato_Late_blight",
"Tomato_Leaf_Mold",
"Tomato_Septoria_leaf_spot",
"Tomato_Target_Spot",
"Tomato_Tomato_YellowLeaf__Curl_Virus",
"Tomato_Spider_mites_Two_spotted_spider_mite"

]


solutions = {

"Pepper__bell___Bacterial_spot":
"Bacterial spot detected. Remove infected leaves and apply copper based spray.",

"Pepper__bell___healthy":
"No disease detected. Plant is healthy.",


"Potato___Early_blight":
"Early blight detected. Remove infected leaves, maintain crop hygiene and apply fungicide.",

"Potato___healthy":
"No disease detected. Plant is healthy.",

"Potato___Late_blight":
"Late blight detected. Avoid excess moisture and use suitable fungicide.",


"Tomato_Bacterial_spot":
"Bacterial spot detected. Remove infected leaves and avoid overhead watering.",

"Tomato_Early_blight":
"Early blight detected. Remove affected leaves and apply copper based fungicide.",

"Tomato_Late_blight":
"Late blight detected. Reduce moisture and improve air circulation.",

"Tomato_Leaf_Mold":
"Leaf mold detected. Increase ventilation and reduce humidity.",

"Tomato_Septoria_leaf_spot":
"Septoria leaf spot detected. Remove infected leaves and avoid wet foliage.",

"Tomato_Target_Spot":
"Target spot detected. Remove infected plant debris and apply treatment.",

"Tomato_Tomato_YellowLeaf__Curl_Virus":
"Yellow leaf curl virus detected. Control whiteflies and remove infected plants.",

"Tomato_Spider_mites_Two_spotted_spider_mite":
"Spider mites detected. Use miticide or biological control."

}


st.title("🌱 AI Crop Disease Detection")

st.write("Upload crop leaf image to detect disease")


uploaded_file = st.file_uploader(
    "Choose image",
    type=["jpg","jpeg","png"]
)


if uploaded_file is not None:


    img = image.load_img(
        uploaded_file,
        target_size=(224,224)
    )


    st.image(
        img,
        caption="Uploaded Leaf"
    )


    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    prediction = model.predict(img_array)


    disease = class_names[
        np.argmax(prediction)
    ]


    confidence = np.max(prediction) * 100


    st.success(
        f"Disease: {disease}"
    )


    st.info(
        f"Confidence: {confidence:.2f}%"
    )


    st.subheader("Treatment")


    st.write(
        solutions.get(
            disease,
            "Treatment information unavailable"
        )
    )