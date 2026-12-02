```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

df = pd.read_csv("spam.csv", encoding="latin-1")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Keep v1 and v2 if present, otherwise first two columns
if "v1" in df.columns and "v2" in df.columns:
    data = df[["v1", "v2"]].dropna().copy()
    data.columns = ["label", "message"]
else:
    data = df.iloc[:, :2].dropna().copy()
    data.columns = ["label", "message"]

print("Class counts:\n", data["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

svm_model = SVC(kernel="linear", C=1.0, random_state=42)
svm_model.fit(X_train_tfidf, y_train)

y_pred = svm_model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
report = classification_report(y_test, y_pred, digits=4)

print(f"Accuracy: {acc:.4f}")
print("Confusion Matrix [ham, spam]:\n", cm)
print("Classification Report:\n", report)

sample_msgs = [
    "Congratulations! You have won a free $1000 gift card. Click here to claim now!",
    "Hey, are we still meeting for lunch at 1 PM today?"
]
preds = svm_model.predict(vectorizer.transform(sample_msgs))
for m, p in zip(sample_msgs, preds):
    print(f"Sample -> [{p.upper()}] {m}")


```

```text
Shape: (5572, 5)
Columns: ['v1', 'v2', 'Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4']
     v1                                                                                                                                                           v2 Unnamed: 2 Unnamed: 3 Unnamed: 4
0   ham                                              Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...        NaN        NaN        NaN
1   ham                                                                                                                                Ok lar... Joking wif u oni...        NaN        NaN        NaN
2  spam  Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's        NaN        NaN        NaN
3   ham                                                                                                            U dun say so early hor... U c already then say...        NaN        NaN        NaN
4   ham                                                                                                Nah I don't think he goes to usf, he lives around here though        NaN        NaN        NaN
Class counts:
 label
ham     4825
spam     747
Name: count, dtype: int64
Accuracy: 0.9812
Confusion Matrix [ham, spam]:
 [[964   2]
 [ 19 130]]
Classification Report:
               precision    recall  f1-score   support

         ham     0.9807    0.9979    0.9892       966
        spam     0.9848    0.8725    0.9253       149

    accuracy                         0.9812      1115
   macro avg     0.9828    0.9352    0.9572      1115
weighted avg     0.9812    0.9812    0.9807      1115

Sample -> [SPAM] Congratulations! You have won a free $1000 gift card. Click here to claim now!
Sample -> [HAM] Hey, are we still meeting for lunch at 1 PM today?


```

## AIM

To write a program to implement the **Support Vector Machine (SVM)** algorithm for **Spam Mail Detection** using `spam.csv` (5,572 messages: 4,825 `ham` and 747 `spam`).

## Equipments Required

* **Hardware:** PCs
* **Software:** Anaconda – Python 3.7+ Installation / Jupyter Notebook (with `pandas` and `scikit-learn`)

## Algorithm

1. **Import Libraries:** Load `pandas`, `train_test_split`, `TfidfVectorizer`, `SVC`, and evaluation metrics (`accuracy_score`, `confusion_matrix`, `classification_report`).
2. **Load & Clean Dataset:** Read `spam.csv` (`encoding="latin-1"`), select the label (`v1`) and text (`v2`) columns, and remove any missing rows.
3. **Train-Test Split:** Split the dataset into training (80%) and testing (20%) sets using stratified sampling (`stratify=y`) to preserve the `ham`/`spam` ratio.
4. **Feature Extraction (TF-IDF):** Transform raw text messages into numerical TF-IDF feature vectors (`stop_words="english"`, `max_features=5000`), fitting strictly on `X_train` and transforming `X_test`.
5. **Train & Evaluate SVM Classifier:** Train an `SVC(kernel="linear", C=1.0, random_state=42)` model on the training TF-IDF features, predict on `X_test`, and compute accuracy, confusion matrix, precision, recall, and F1-score.

## Program

```python
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: Darshan J
RegisterNumber: 212224020008
*/

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def main() -> None:
    df = pd.read_csv("spam.csv", encoding="latin-1")
    data = df[["v1", "v2"]].dropna().copy()
    data.columns = ["label", "message"]

    print("SVM For Spam Mail Detection")
    print("Dataset Shape:", data.shape)
    print(data["label"].value_counts().to_dict())

    X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    svm_model = SVC(kernel="linear", C=1.0, random_state=42)
    svm_model.fit(X_train_tfidf, y_train)

    y_pred = svm_model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

    print(f"\nTest Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print("\nConfusion Matrix (rows: actual [ham, spam], cols: predicted [ham, spam]):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    sample_messages = [
        "Congratulations! You have won a free $1000 gift card. Click here to claim now!",
        "Hey, are we still meeting for lunch at 1 PM today?",
    ]
    sample_preds = svm_model.predict(vectorizer.transform(sample_messages))
    print("Sample Predictions:")
    for msg, pred in zip(sample_messages, sample_preds):
        print(f"  [{pred.upper()}] {msg}")


if __name__ == "__main__":
    main()

```

## Output

```text
SVM For Spam Mail Detection
Dataset Shape: (5572, 2)
{'ham': 4825, 'spam': 747}

Test Accuracy: 0.9812 (98.12%)

Confusion Matrix (rows: actual [ham, spam], cols: predicted [ham, spam]):
[[964   2]
 [ 19 130]]

Classification Report:
              precision    recall  f1-score   support

         ham     0.9807    0.9979    0.9892       966
        spam     0.9848    0.8725    0.9253       149

    accuracy                         0.9812      1115
   macro avg     0.9828    0.9352    0.9572      1115
weighted avg     0.9812    0.9812    0.9807      1115

Sample Predictions:
  [SPAM] Congratulations! You have won a free $1000 gift card. Click here to claim now!
  [HAM] Hey, are we still meeting for lunch at 1 PM today?

```

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **ham** | 0.9807 | 0.9979 | 0.9892 | 966 |
| **spam** | 0.9848 | 0.8725 | 0.9253 | 149 |
| **Accuracy / Macro / Weighted** | **0.9828** (macro) | **0.9352** (macro) | **0.9812** (accuracy) | **1115** |

## Result

Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
