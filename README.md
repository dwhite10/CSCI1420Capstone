This project uses logistic regression to predict the probability that an NFL 
team converts a fourth-down attempt, given that it chooses to go for it. It uses 
regular-season NFL play-by-play data from 2009 through 2025, downloaded using 
the nflreadpy package.

The model uses 7 features that are known before the play begins: yards to go, 
the log of yards to go, an indicator for exactly one yard to go, yards from the
opponent's end zone, score differential, seconds remaining in the game, and 
whether the offense is the home team.

The project is organized into one main Python script, fourth_down_logistic.py. 
This script downloads and processes the data, trains the logistic regression 
model using mini-batch SGD, compares different L2 regularization strengths, and 
evaluates the final model. It also generates plots comparing predicted and 
actual conversion rates by yards to go.

The processed dataset is saved as fourth_down_output/fourth_down_attempts.csv. 
The validation and test plots are saved in fourth_down_output/figures/.

The project was run using Python 3.10.6 with NumPy 1.26.4, pandas 2.2.3, 
nflreadpy 0.1.5, matplotlib, and pyarrow. To install the required packages, run:

pip install numpy==1.26.4 pandas==2.2.3 nflreadpy==0.1.5 matplotlib pyarrow

To run the project, navigate to the directory containing fourth_down_logistic.py
and run:

python fourth_down_logistic.py

The script downloads the NFL play-by-play data, processes it, trains the model, 
and evaluates the different regularization strengths using the validation 
seasons. With RUN_TEST set to True, it also retrains the selected model using 
the training and validation seasons together and evaluates it on the 2024 and 
2025 test seasons. The script saves the processed dataset and both plots in the 
fourth_down_output directory.

The random seed is set to 10 to make the results reproducible. The logistic 
regression model and SGD routine were written from scratch, but were initially 
influenced by the Homework 4 code. The external resources used were the 
nflverse and nflfastR play-by-play data, nflreadpy to download the data, and 
NumPy, pandas, and matplotlib for calculations and plots.

Citations:

1. nflverse play-by-play data (produced by the nflfastR project), used for all 
regular-season play data from 2009 through 2025. 
https://github.com/nflverse and https://www.nflfastr.com/
2. nflreadpy (v0.1.5), Python package for loading nflverse data: 
https://github.com/nflverse/nflreadpy
3. NumPy (v1.26.4). Harris, C.R., et al. "Array programming with NumPy." 
Nature 585, 357-362 (2020). https://numpy.org
4. pandas (v2.2.3). McKinney, W. "Data Structures for Statistical Computing in 
Python." Proceedings of the 9th Python in Science Conference (2010). 
https://pandas.pydata.org
5. matplotlib. Hunter, J.D. "Matplotlib: A 2D Graphics Environment." 
Computing in Science & Engineering 9(3), 90-95 (2007). https://matplotlib.org
6. pyarrow (Apache Arrow), used by nflreadpy for data conversion: 
https://arrow.apache.org/docs/python/