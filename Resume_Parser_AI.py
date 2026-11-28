import pandas as pd
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("AI Resume Parser Start Ho Raha Hai...")

try:
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
except:
    pass

stop_words = set(stopwords.words('english'))

def clean(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    words = word_tokenize(text)
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Agar Resume.csv nahi hai to khud bana lo
if not os.path.exists('Resume.csv'):
    print("Resume.csv nahi mili, main khud bana raha hun...")
    data = {
        'Category': ['Python Developer', 'HR Manager', 'Python Developer', 'Designer', 'Data Scientist'],
        'Resume_str': [
            'Python Django Flask SQL Machine Learning Pandas',
            'HR recruitment communication management hiring',
            'Python SQL JavaScript Django REST API MySQL',
            'Photoshop Illustrator Figma UI UX Design',
            'Python Machine Learning Pandas Numpy SQL TensorFlow'
        ]
    }
    pd.DataFrame(data).to_csv('Resume.csv', index=False)
    print("Resume.csv ban gayi!")

df = pd.read_csv('Resume.csv')
print(f"Dataset Mil Gaya! Total Resumes: {len(df)}")

if 'Resume_str' in df.columns:
    resume_col = 'Resume_str'
elif 'Resume' in df.columns:
    resume_col = 'Resume'
else:
    resume_col = df.columns[1]

print(f"Resume wala column: {resume_col}")

print("Resumes Clean Ho Rahe Hain...")
df['cleaned'] = df[resume_col].apply(clean)

print("\n-----------------------------------")
job = input("Job Description Likho (Jaise: Python Developer with SQL): ")
job_clean = clean(job)

all_text = list(df['cleaned']) + [job_clean]
vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform(all_text)

job_vec = tfidf[-1]
resume_vec = tfidf[:-1]
scores = cosine_similarity(job_vec, resume_vec)[0]
df['Score'] = scores * 10

top5 = df.sort_values(by='Score', ascending=False).head(5)

print("\n========== TOP 5 BEST RESUMES ==========")
for i, (index, row) in enumerate(top5.iterrows(), 1):
    cat = row['Category'] if 'Category' in df.columns else "Resume"
    print(f"\n{i}. Category: {cat}")
    print(f"   Score: {row['Score']:.2f} / 10")
    print(f"   Resume Preview: {str(row[resume_col])[:200]}...")

print("\nHo Gaya! Project Complete!")
input("\nBand karne ke liye Enter dabao...")