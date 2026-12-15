# 154-Final

My topic is on whether or not NFL upset losses affect self reported Mental Health. It's basically a project where I test an idea I had for closing the gap between sports markets and other markets to try and game it. I used Random Forests, Bayesian CART and BART. Yes, I know I only had to use one, but I figured I might as well do both since they are pretty much the same.

So in relation to the python files, I originally didn't really read projectGuide154.pdf so I actually did all the work for the visuals in python. Why? you might ask. Well, I have used python extensively and I knew that there would be some super niche package out there that would allow me to just run the regression with one line of code. I was right, but in a bad way, so I attached the .py files for the analysis and visuals. It is now currently a plane flight since I made such silly mistake. Thus, I have some notion of mental fortitude to work on the R equivalent. Back to the python files. It was actually simpler than it looks. I went back on some of my previous work files to data scrapers and create 154.1.py and 154.2.py, which will be handy dandy in scraping all the data into your PC. The data is then unnecessary to download from my github. Just run 154.1.py and 154.2.py in that order. It used to be a runnable file but I bricked my PC on 154.9.py, so I had to convert them into terminal scripts. Just copy and paste the entire script into your terminal and click enter. Keep that terminal instance open since you will have to run 7 more scripts on it.

Now, run all the other .py files in order of their 10th place decimal character's integer value the same way as before. Just copy and paste into your terminal and click enter. This will take time. I have the clunkiest most overclocked and overtuned PC and running all the files still took roughly 35 minutes.

When you are done, there should be a folder in the directory you are in called figures and if you open it up, it will have all the visuals. If you are psychotic enough to want the full regression you can type the following into your terminal:
specs
after 154.4.py.
No appropriate seeds are required because MCMC actually spams like 10 billion trees (this is a hyperbole) so it will always be close enough to the true mean up to 4 decimal points. 

The credited python packages:
numpy, pandas, matplotlib, scipy, sklearn, stochtree

Just a heads up: try and put all of the .py files in a folder first and go to that directory in terminal before the plug and chug.
