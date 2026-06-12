# Student Performance Predictor

## About

This is my first Machine Learning project.

The goal of this project is to predict a student's average score using information such as:

* Gender
* Race/Ethnicity
* Parental Level of Education
* Lunch Type
* Test Preparation Course

The project is being developed as part of my Machine Learning learning journey.

## Current Features

* Load dataset using Pandas
* Create average score target variable
* Encode categorical features
* Perform train/test split
* Train a Linear Regression model
* Train a Decision Tree model
* Generate predictions
* Evaluate models using Mean Absolute Error (MAE)

## Technologies Used

* Python
* Pandas
* Scikit-Learn

## Dataset

Student Performance Dataset containing:

* Math Score
* Reading Score
* Writing Score
* Student demographic information

## Results

| Model                   | MAE   |
| ----------------------- | ----- |
| Linear Regression       | 9.82  |
| Decision Tree Regressor | 11.50 |

Lower MAE indicates better performance.

For this dataset, Linear Regression performed better than the Decision Tree model.

## Future Improvements

* Analyze feature importance
* Experiment with additional models
* Improve feature engineering
* Save trained models
* Build a simple prediction interface
