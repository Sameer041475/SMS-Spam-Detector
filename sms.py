import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('punkt')
nltk.download('stopwords')

ps = PorterStemmer()

def transform_text(message):
    message = message.lower()
    message = nltk.word_tokenize(message)

    y = []
    for i in message:
        if i.isalnum():
            y.append(i)

    message = y[:]
    y.clear()

    for i in message:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    message = y[:]
    y.clear()

    for i in message:
        y.append(ps.stem(i))

    return " ".join(y)

# ✅ load trained files
tfidf = pickle.load(open('tfidf_new.pkl','rb'))   # vectorizer
model = pickle.load(open('model_new.pkl','rb'))   # model)

st.title("📩 Email/SMS Spam Classifier")

input_sms = st.text_input("Enter the message")

if st.button("Predict"):
    if input_sms.strip() != "":
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])

        # st.write("Vector shape:", vector_input.shape)
        # st.write("Model expects:", model.n_features_in_)
        result = model.predict(vector_input)[0]

        if result == 1:
            st.error("SPAM 🚫")
        else:
            st.success("NOT SPAM ✅")
    else:
        st.warning("Please enter a message")

