# Loan Approval Prediction System

A Flask web application that predicts whether a loan application is likely to be **approved** or **rejected**, using a Decision Tree Classifier.

## Features

- User registration, login and logout with hashed passwords
- Add, view, update, delete, search and filter applicants
- Loan prediction with confidence score
- Dashboard with totals and Chart.js charts
- Decision tree visualization, confusion matrix and accuracy
- Rule-based chatbot for loan and app questions

## Tech stack

Python, Flask, SQLite, scikit-learn, NumPy, Matplotlib, HTML, CSS, Bootstrap 5, Chart.js

## Input features

Annual income (₹), age (18-75), credit score (300-900), loan amount (₹) and employment status. The model also uses the loan-to-income ratio.

## Screenshots

### Home

![Home page](assets/home.png)

### Dashboard

![Dashboard](assets/dashboard.png)

### Decision tree

![Decision tree](assets/decisiontree.png)

### Chatbot

![Chatbot](assets/chatbot.png)

## Project structure

```
├── app.py
├── db.sqlite
├── README.md
├── assets/
│   ├── home.png
│   ├── dashboard.png
│   ├── decisiontree.png
│   └── chatbot.png
└── templates/
    ├── index.html        (home page and shared layout)
    ├── login.html
    ├── register.html
    ├── dashboard.html
    ├── add_loan.html
    ├── view_loans.html
    ├── prediction.html
    ├── chatbot.html
    └── about.html
```

## Installation

Requires Python 3.9 or later.

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS/Linux
pip install flask scikit-learn numpy matplotlib
python app.py
```

Open http://127.0.0.1:5000, register, log in and add an applicant. An internet connection is needed for Bootstrap, Chart.js and fonts.

## Model

The tree (maximum depth 6) is trained on 3,000 synthetic records with an 80/20 train-test split and reaches 96% test accuracy. This reflects the generated rules, not real-world performance.

## Limitations

For learning purposes only; predictions are not lending decisions. Before public hosting, set a fixed `SECRET_KEY`, use HTTPS and a production server, and hide detailed error messages.
