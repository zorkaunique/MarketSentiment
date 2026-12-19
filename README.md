**This repository contains the code for the final exam project for News and Market Sentiment Analytics DSK822 Exam.**


In the data folder all .csv files can be found. There are three subfolders inside, first for the filtered data which was split into train and test. Then the labeled data folder which hold all the labeled .csv files. Then lastly the financial analysis folder holds all findings in regards to next-day market movement. 

In the code folder all code and python files can be found that support the exam project.
In the code folder you can find:
  - datacleaning.ipynb - This jupyter notebook contains the initial data cleaning and splitting
  - inspect_human_labels.py - This python filescontains a quick code to check the distribution of sentiments in the manually labeled instances
  - label_trainingdata.py - This python file contains the code for instructing the LLM to label the 5000 training instances
  - smallmodel.py - This python file contains the small FinSense models import and training
  - evaluate_llm.py - This python file contains the LLM's prediciton on the 300 manually labeled instances
  - evaluate_small_nodel.py - This python file contains the FinSense's prediciton on the 300 manually labeled instances
  - evaluate_big_model.py - This python file contains the FinBert's prediction on the 300 manually labeled instances
  - evaluate_market_direction.py - This python file contains the next-day market movement evaluation code
